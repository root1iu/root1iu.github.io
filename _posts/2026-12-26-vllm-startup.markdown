---
layout: post
title:  "vllm 启动加速实践"
date:   2026-12-26 
categories: [infra]
---

最近在做 deepseek V4.1 Flash 的推理优化，需要反复进行 profiling，每次都需要重启一次 vllm 服务，重启一次需要好几分钟，非常影响效率，所以尝试做了一下 vllm 启动加速，把时间压缩到 56s，分享一下做的一些调整

优化后整体情况如下：

| 阶段 | 优化前 | 优化后 | 节省时间 | 占总节省时间 |
|---|---:|---:|---:|---:|
| 模型加载 | 186.77 s | 21.42 s | 165.35 s | 40.5% |
| 引擎初始化 | 225.50 s | 15.68 s | 209.82 s | 51.4% |
| 其余时间 | 52.31 s | 19.03 s | 33.28 s | 8.1% |
| 总时间 | 464.58 s | 56.13 s | 408.45 s | 100% |

## 1 模型加载速度优化

### 1.1 权重加载加速

* EP 专家过滤（\-\-enable-ep-weight-filter）：根据 EP 的初始布局列出本 rank 需要的专家，包括冗余副本，其他专家直接跳过，避免 rank 加载部分不属于自己的专家权重，耗时：14.05 s -> 11.37 s

### 1.2 Engram 加载加速

- 分摊首次触页：把共享内存按页分成 8 段，每个 rank 负责一段，并发触页（在每一页的第一个字节写零，让内核提前把这些页准备好），等 8 个 rank 都写完，再调用 cudaHostRegister 注册主机内存
- 直接解包到目标表：rank 0 开多个线程查完表就把两个字节写到最终位置，不再用临时数组（原来 rank 0 每次用 NumPy 处理 32,768 行，先把结果写到临时数组 decoded，再用 copy_ 复制到共享表）
- 复用 CPU 共享内存：把展开后的两张表留在共享内存里，新进程核对权重文件、表布局和分块校验值，命中后跳过触页和解包
- 分片加载：将 Engram 的 24 个哈希列分给 8 个 rank，每个 rank 负责 3 列，分别使用多个 OpenMP 线程解包，每个 rank 需要处理的数据从约 3.84 亿行降到 4800 万行

| 优化方式                             | 加载均值 |
| ------------------------------------ | -------: |
| 原版                                 |  498.3 s |
| 多线程解包 + 并行触页                |  108.5 s |
| 多线程解包 + 并行触页 + 复用原有内存 |   41.9 s |

### 1.3 模型加载器

简单对比了一下不同的加载器

* Safetensors:  默认通过 mmap 将权重文件映射到进程地址空间，访问对应内存时由操作系统按需加载文件页，已经命中 Page Cache 的数据可以直接从主机内存获取，随后将权重复制到 GPU，所以多个 rank 可能访问同一份数据
* FastSafetensors：不同的 GPU 在划定的一定区域内取，尽量减少重复读取，读取到 GPU 之后用 NCCL 在 GPU 之间共享权重（FastSafetensors 也支持 GDS 和 流水线，InstantTensor 的优势在于流水线的调度和重叠效率）
* InstantTensor：把流程流水线化，SSD -> PCIe -> GPU -> NCCL -> GPU 流水线化，并行执行
  * 普通模式：SSD -> PCIe -> CPU Mem -> PCIe -> GPU -> NCCL -> GPU
  * GDS 模式：SSD -> PCIe -> GPU -> NCCL -> GPU

| 加载器 | P 主加载 | D 主加载 |
|---|---:|---:|
| 原生 Safetensors | **25.55** | **10.79** |
| InstantTensor 默认 | 98.76 | 108.91 |
| InstantTensor (backend=MMAP) | 28.36 | 15.21 |
| fastsafetensors 分块 | 99.15 | 108.64 |

本次测试均开启 EP 专家过滤，InstantTensor 在当前 vLLM 实现中会关闭跨 GPU 协同读取，FastSafeTensors 经过适配后也采用各 rank 独立读取的方式，也未开启 GDS（正常情况下，按 InstantTensor 的[测试](https://github.com/scitix/InstantTensor/blob/main/docs/benchmark.md)，InstantTensor 应该更快才对）

我们这里 Safetensors 比 InstantTensor 更快，我理解是因为我们的场景是在同个 node 上的 pod 重启，node 上的 Page Cache 已经有权重相关缓存了，所以 Safetensors 要比默认冷启要快点，而且开了 EP 过滤，这个开关会导致 InstantTensor 的 GPU 协同失效，InstantTensor 能力也没发挥出来

## 2. 编译产物复用

第一次启动模型时，收集 FlashInfer、Triton、DeepGEMM、TileLang、CUDA 的编译缓存，以及 vLLM 的 modelinfos。打包时保留路径和时间戳，逐文件计算校验值，后续重建 Pod 时提前恢复这些文件，避免相同算子重复编译

|              | 主权重加载 | 模型加载 | 引擎初始化 |                         命令到 Ready |
| -----------: | ---------: | -------: | ---------: | -----------------------------------: |
| 首次生成缓存 |    11.27 s |  96.21 s |   225.64 s | 357.07 s（已包含前面的权重加载优化） |
|     复用缓存 |    11.26 s |  21.15 s |    15.30 s |                              55.44 s |

这里面有个疑问，编译产物复用应该是引擎初始化这块的内容，为什么模型加载也会有优化？和 AI 学习了一下，vLLM 的 Model loading 还包含权重后处理，FlashInfer 在这个阶段会触发算子的 JIT 编译，所以编译缓存同时影响模型加载和引擎初始化

```
Model Loading
│
├── 创建模型结构
├── 分配模型参数内存
├── 加载主模型权重             <- Loading weights took
├── 主模型权重后处理
│   └── FlashInfer JIT   <- 编译缓存生效
├── 加载草稿模型权重
├── 草稿模型权重后处理
│   └── FlashInfer JIT   <- 编译缓存生效
│
└── Model loading took

Engine Initialization
├── Profile
├── 创建 KV Cache
├── 算子预热及编译             <- 编译缓存生效
└── CUDA Graph 捕获
```

## 3 其他优化？

[SwiftReboot](https://arxiv.org/pdf/2612.16000#page=5) 可能是个好思路，它将 GPU 资源交给独立的常驻服务管理，把 GPU 资源交给独立的常驻服务，配置不变时，新引擎能接着用原来的权重、通信组和图。

主引擎通过代理调用常驻服务持有的 CUDA、NCCL 资源，备用引擎是另一个客户端，提前导入框架、解析配置。主引擎退出后，常驻服务先禁止旧会话继续访问资源，等已提交的操作完成，再让备用引擎接管

![SwiftReboot]({{ site.baseurl }}/assets/images/swiftreboot.drawio.svg)

论文在单机 8 张 H100 上保持配置不变，用 SIGKILL 结束主引擎，从故障计到替代引擎就绪

| 模型 | SGLang 重启 | SwiftReboot 接管 | 加速比 |
|---|---:|---:|---:|
| Qwen3-235B-A22B | 130.2 s | 6.6 s | 19.7× |
| DeepSeek-V4-Flash | 102.1 s | 7.0 s | 14.6× |

