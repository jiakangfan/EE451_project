Baseline: Dynamo
          vLLM requirement: vLLM 0.31.0
          CUDA requirement: CUDA 13.0
          
Baseline model:
          Qwen3-8B
          

test model:
          Qwen--Qwen3-1.7B
          num_hidden_layers   = 28
          num_key_value_heads = 8
          head_dim            = 128

GPU: L40S


How vLLM router work?

testing: 
       -负载生成器发出请求 记下t0  然后发送对应文本
