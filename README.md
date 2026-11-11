Baseline: Dynamo 1.6.0
          vLLM requirement: vLLM 0.31.0
          CUDA requirement: CUDA 13.0
          
Baseline model:
          Qwen3-8B

Baseline strategy:

          cache only
          round robin
          least load
          our strategy: based on the estimated latency
          of each GPU 
          est = pending_ms[i] + prefill_ms(n, c)
           
          

test model:
          Qwen/Qwen3-1.7B
          num_hidden_layers   = 28
          num_key_value_heads = 8
          head_dim            = 128

GPU: L40S


How vLLM router work?

testing: 
       -负载生成器发出请求 记下t0  然后发送对应文本
       -收到第一个 token 记下 t1，TTFT = t1 - t0
       
-smoke.sl ensure that vLLM can run on L40S
