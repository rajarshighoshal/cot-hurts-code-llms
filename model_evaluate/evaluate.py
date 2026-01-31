import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from evaluate import load
from data_loader.human_eval_python import HumanEvalPython
from models.codellama.codellama import CodeLlamaModel, CodeLlamaWithTransformerLens
from utils import load_checkpoint, save_checkpoint


def pass_at_k(test_cases, prompt_sample_responses, k):
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    code_eval_metric = load("code_eval")
    results = code_eval_metric.compute(
        references=test_cases,
        predictions=prompt_sample_responses,
        k=k
    )
    return results


# Bleu score from 0 to 1. Higher value means better quality of the generated responses.
def bleu_score(reference_texts, prompt_sample_responses):
    bleu_metric = load("bleu")
    results = bleu_metric.compute(
        predictions=prompt_sample_responses,
        references=reference_texts
    )
    return results


def top_k_scores_plus_entropy(scores, k=50):
    # scores shape is (num_sequences, vocabulary_size)
    top_scores, top_indexs = torch.topk(scores, k=k, dim=1)
    # probs shape is (num_sequences, k)
    probs = torch.softmax(top_scores, dim=-1)
    # Taking 1e-10 to avoid NAN
    # Entropy shape is (num_sequences,)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)

    return entropy, top_indexs, top_scores


def run_codellama_with_humaneval(device, log_results_to_file=None):
    # Load CodeLlama model
    torch.manual_seed(42)
    codellama_model = CodeLlamaModel(device)
    codellama_model.load_config()
    codellama_model.load_model()

    checkpoint_file = codellama_model.config.checkpoint.filename
    checkpoint = load_checkpoint(checkpoint_file)
    human_eval_obj = HumanEvalPython()

    # Generate response for the humaneval
    for row in human_eval_obj.data.itertuples():
        if row.task_id in checkpoint:
            print(f"Skipping {row.task_id}, already done.")
            continue
        prompt = row.prompt
        test = row.test

        print(f"\nGenerating for {row.task_id} ...")
        outputs, inputs = codellama_model.generate_response(prompt)

        sequences = outputs.sequences
        scores = outputs.scores
        # hidden_states = outputs.hidden_states
        # attentions = outputs.attentions

        top_k_score_data = []
        for num_sequence_score in scores:
            top_k_entropy, top_k_indxs, top_k_scores = top_k_scores_plus_entropy(
                num_sequence_score, k=codellama_model.config.entropy.top_k)
            top_k_entropy = top_k_entropy.cpu().numpy().tolist()
            top_k_indxs = top_k_indxs.cpu().numpy().tolist()
            top_k_scores = top_k_scores.cpu().numpy().tolist()
            top_k_score_data.append((top_k_entropy, top_k_indxs, top_k_scores))

        top_k_entropy, top_k_indxs, top_k_scores = zip(*top_k_score_data)

        outputs_decode = codellama_model.tokenizer.batch_decode(sequences, skip_special_tokens=True)
        input_len = inputs["input_ids"].shape[1]
        # Remove the prompt from output
        generated_tokens = sequences[:, input_len:]
        gen_decoded = codellama_model.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        # Add pass/fail of decoded response
        pass_results = []
        for decode in outputs_decode:
            pass_k_res, _ = pass_at_k([test], [[decode]], k=[1])
            pass_results.append(pass_k_res["pass@1"])

        checkpoint[row.task_id] = {
            "test": test,
            "prompt": prompt,
            "canonical_solution": row.canonical_solution,
            "decoded": outputs_decode,
            "gen_decoded": gen_decoded,
            "pass_results": pass_results,
            "top_k_entropy": top_k_entropy,
            "top_k_indxs": top_k_indxs,
            "top_k_scores": top_k_scores
        }
        save_checkpoint(checkpoint_file, checkpoint)

        print(f"{row.task_id}: generated")
        torch.cuda.empty_cache()

    # Add generation config values to the log file
    if log_results_to_file is not None:
        with open(log_results_to_file, "a") as f:
            f.write("======================================\n")
            f.write(f"Model: {codellama_model.model_name}\n")
            f.write("Generation Config:\n")
            for k, v in codellama_model.config.generate.__dict__.items():
                f.write(f"  {k}: {v}\n")

    return codellama_model


def evaluate_codellama_metrics_with_humaneval(checkpoint_file, k=None, log_results_to_file=None,
                                              calculate_bleu=False, plot_entropy=False):
    checkpoint = load_checkpoint(checkpoint_file)
    test_cases = []
    prompt_sample_responses = []
    sample_responses = []
    reference_texts = []
    entropies = []
    pass_results = []
    for task_id, data in checkpoint.items():
        test_cases.append(data["test"])
        prompt_sample_responses.append(data["decoded"])
        sample_responses.append(data["gen_decoded"])
        reference_texts.append(data["canonical_solution"])
        entropies.append(data["top_k_entropy"])
        pass_results.append(data["pass_results"])

    if k is None:
        k = [1, 5]

    # Evaluate pass@k metric
    pass_k_data, pk_results = pass_at_k(test_cases, prompt_sample_responses, k=k)
    for i in k:
        print(f"pass@{i}: {pass_k_data[f"pass@{i}"]}\n")

    # Evaluate BLEU score
    final_bleu = None
    if calculate_bleu:
        best_responses = []
        idx = 0
        for sample_response, ref in zip(sample_responses, reference_texts):
            scores = [
                bleu_score([ref], [response])["bleu"] for response in sample_response
            ]
            print(f"Best BLEU for prompt: {idx}: {max(scores)}\n")
            best_response = sample_response[scores.index(max(scores))]
            best_responses.append(best_response)
            idx += 1

        final_bleu = bleu_score(reference_texts, best_responses)["bleu"]
        print(f"BLEU Score: {final_bleu}\n")

    if plot_entropy:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 10))

        for idx in range(len(sample_responses)):
            entropy_data = entropies[idx]
            pass_result = pass_results[idx]
            t_entropy = torch.tensor(entropy_data)
            t_pass_result = torch.tensor(pass_result, dtype=torch.bool)
            pass_entropy = t_entropy[:, t_pass_result]
            fail_entropy = t_entropy[:, ~t_pass_result]
            succ_avg_entropy = pass_entropy.mean(dim=1).tolist()
            fail_avg_entropy = fail_entropy.mean(dim=1).tolist()
            ax1.plot(succ_avg_entropy)
            ax2.plot(fail_avg_entropy)
        ax1.set_title(f"Entropy Curve — Success Predictions with CodeLlama model on HumanEval Data")
        ax1.set_xlabel("Token Index")
        ax1.set_ylabel("Entropy")
        ax1.grid(True)

        ax2.set_title(f"Entropy Curve — Failure Predictions with CodeLlama model on HumanEval Data")
        ax2.set_xlabel("Token Index")
        ax2.set_ylabel("Entropy")
        ax2.grid(True)

        fig.savefig(f"entropy_codellama_humaneval_pass_vs_failed.png")
        plt.close()

    # Add pass k metric results to the log file
    if log_results_to_file is not None:
        with open(log_results_to_file, "w") as f:
            f.write("\nMetrics:\n")
            for i in k:
                f.write(f"  pass@{i}: {pass_k_data[f"pass@{i}"]}\n")
            if calculate_bleu:
                f.write(f"  BLEU Score: {final_bleu}\n")
            f.write("======================================\n\n")

    return pass_k_data, pk_results, final_bleu


def plot_overall_entropy_btw_success_failure_pred(checkpoint_file):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    success_entropies = []
    failure_entropies = []

    min_s_token_len = float('inf')
    min_f_token_len = float('inf')

    checkpoint = load_checkpoint(checkpoint_file)
    entropies = []
    pass_results = []
    for task_id, data in checkpoint.items():
        entropies.append(data["top_k_entropy"])
        pass_results.append(data["pass_results"])

    for idx in range(len(entropies)):
        entropy_data = entropies[idx]
        pass_result = pass_results[idx]
        # shape is (num_token, score)
        t_entropy = torch.tensor(entropy_data)
        t_cd = torch.tensor(pass_result, dtype=torch.bool)
        pass_entropy = t_entropy[:, t_cd]
        fail_entropy = t_entropy[:, ~t_cd]

        if pass_entropy.shape[1] > 0:
            mean_res = pass_entropy.mean(dim=1)
            success_entropies.append(mean_res)
            if mean_res.shape[0] < min_s_token_len:
                min_s_token_len = mean_res.shape[0]

        if fail_entropy.shape[1] > 0:
            # shape is (num_token,)
            mean_res = fail_entropy.mean(dim=1)
            failure_entropies.append(mean_res)
            if mean_res.shape[0] < min_f_token_len:
                min_f_token_len = mean_res.shape[0]

    if len(success_entropies) > 0:
        s_e_t = [se[:min_s_token_len] for se in success_entropies]
        succ_avg_entropy = torch.stack(s_e_t).mean(dim=0)
        ax.plot(succ_avg_entropy, label="Success Predictions")

    if len(failure_entropies) > 0:
        f_e_t = [fe[:min_f_token_len] for fe in failure_entropies]
        fail_avg_entropy = torch.stack(f_e_t).mean(dim=0)
        ax.plot(fail_avg_entropy, label="Failed Predictions")

    ax.set_title(f"Entropy Curve — Success/Failed Predictions on HumanEval Data")
    ax.set_xlabel("Token Index")
    ax.set_ylabel("Entropy")
    plt.grid(True)

    fig.savefig(f"entropy_plot_success_vs_failed.png")


# Mechanistic Interpretation
def store_logits_caches(read_checkpoint_file, prompt_logits_caches_file="prompt_logits_caches.pt"):
    checkpoint = load_checkpoint(read_checkpoint_file)

    idx = 0
    max_idx = 4

    final_logits = {}
    final_caches = {}

    # Load model with transformer lens
    codellama_model = CodeLlamaWithTransformerLens()
    codellama_model.load_model()

    for task_id, data in checkpoint.items():
        if idx < max_idx:
            if 1.0 in data["pass_results"]:
                decoded_seq = data['decoded'][data["pass_results"].index(1.0)]
                logits, cache = codellama_model.generate_response_with_transformer(decoded_seq)
                final_logits[idx] = logits.cpu()

                clean_cache = {k: v.cpu().half() for k, v in cache.items()}
                final_caches[idx] = clean_cache

                print(f"Added for {idx} prompt.")
                idx += 1

            torch.cuda.empty_cache()
        else:
            print(f"To avoid memory issue")
            break

    torch.save({"caches": final_caches, "logits": final_logits}, prompt_logits_caches_file)


def plot_layer_contrib(prompt_logits_caches_file="prompt_logits_caches.pt"):
    prompt_wise_layer_contribution = []

    # Load model with transformer lens
    codellama_model = CodeLlamaWithTransformerLens()
    codellama_model.load_model()

    nlayers = codellama_model.cfg.n_layers

    # Load caches
    data = torch.load(prompt_logits_caches_file)
    caches = data["caches"]

    for i in range(len(caches)):
        layer_wise_addition = []
        for layer in range(nlayers):
            # Shape of resid_pre is (batch_size, token_seq, dimension)
            rpre = caches[i][f"blocks.{layer}.hook_resid_pre"][0]
            rpost = caches[i][f"blocks.{layer}.hook_resid_post"][0]
            # Doing L2 norm to capture change in magnitude
            addition = (rpost - rpre).norm(dim=-1).mean().item()
            layer_wise_addition.append(addition)

        prompt_wise_layer_contribution.append(layer_wise_addition)

    prompt_wise_layer_contribution = np.array(prompt_wise_layer_contribution)
    mean_contrib = prompt_wise_layer_contribution.mean(axis=0)
    plt.plot(mean_contrib, label="mean contribution")
    plt.title("Layer Contribution")
    plt.xlabel("Layer")
    plt.ylabel("Change in Residual")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig("codellama_with_human_eval_layer_wise_con")


def plot_head_activation_strength_at_layer(layer, prompt_logits_caches_file="prompt_logits_caches.pt"):
    head_values = []

    # Load caches
    data = torch.load(prompt_logits_caches_file)
    caches = data["caches"]

    # output of all attention heads in layer L.
    # shape is (token_len, num_heads, head_dim)
    # Doing for single prompt response
    z = caches[0][f"blocks.{layer}.attn.hook_z"][0]
    for H in range(z.shape[1]):
        # shape is (token_len, head_dim)
        head_z = z[:, H, :]
        # Taking magnitude since values can be positive and negatives
        val = head_z.norm(dim=-1).mean()
        head_values.append(float(val))

    # Taking top two heads to draw the activation heatmap
    _, top_head_idx = torch.topk(torch.tensor(head_values), k=2)
    top_head_idx = top_head_idx.numpy().tolist()
    plt.bar(range(len(head_values)), head_values)
    plt.title(f"Head Activation Strength in Layer {layer}")
    plt.xlabel("Head")
    plt.ylabel("Mean Head output")
    plt.savefig(f"codellama_human_eval_head_acti_strength_at_layer_{layer}")

    return top_head_idx


def plot_attention_heapmap(layer, head, prompt_logits_caches_file="prompt_logits_caches.pt"):
    # Load caches
    data = torch.load(prompt_logits_caches_file)
    caches = data["caches"]

    # Attention matrix shape is (seq_len, seq_len) (Keys X Queries)
    attn = caches[2][f"blocks.{layer}.attn.hook_pattern"][0, head].float()
    # the raw values have high magnitude difference in precision and plotting it
    # makes the heatmap look flat.
    # Also, adding 1+e-10 to prevent exception in case value is zero.
    log_attn = np.log(attn.numpy() + 1e-10)

    plt.figure(figsize=(10, 5))
    plt.imshow(log_attn, cmap="viridis", aspect='auto')
    # Colorbar for intensity ref
    plt.colorbar(label="Attention Weight")
    plt.title(f"Attention Heatmap at Layer {layer} and Head {head}")
    plt.xlabel("Key tokens")
    plt.ylabel("Query tokens")
    plt.savefig(f"codellama_human_eval_attention_heatmap_at_layer_{layer}_head_{head}")
