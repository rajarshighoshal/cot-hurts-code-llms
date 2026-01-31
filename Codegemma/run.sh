
python generate_inst_based_model.py  ../data/single_function_allinone.saved.jsonl \
        --model $1 \
        --bs 4 \
        --temperature 0.2 \
        --n_samples 5 \
        --resume --max-len 8192 \
        --backend vllm

python pipeline_fix_jsonl_test.py ./data/outputs/single_function_allinone.saved_google_gemma-2-9b-it_temp0.2_n5.jsonl

python calculate_pass_k.py ./data/outputs/single_function_allinone.saved_google_gemma-7b-it_temp0.2_n5.jsonl.result.jsonl