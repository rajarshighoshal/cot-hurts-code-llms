Configuration:

Prompt is designed with chat template:

```
<bos><start_of_turn>user
You are a C/CPP code program repair expert. The following function contains bugs: ... //function ... // test failure outputs...<end_of_turn>
<start_of_turn>model
```

Temperature: 0.2

Dataset: Defects4C with AllInOne data which contains 364 buggy examples.
 

| Model Name                     | Pass@1 | Pass@5      |
|--------------------------------|--------|-------------|
| Codegemma 2B Base              | 1.1%   | 3.29%       |
| Codegemma 7B Instruction Tuned | 6.87%  | **11.813%** |
| Gemma 7B Instruction Tuned     | 2.967% | 6.318%      |
| Gemma 9B Instruction TUned     | 6.263% | 8.241%      |