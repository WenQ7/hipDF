# hipDF I/O 修复与基准验证

2026 年 12 月 2 日在 BW1101（gfx938，约 144 GiB 显存）上执行，软件环境为 DTK 26.10、Clang 17 和 hipBench `21da3e39578cd04e25d884f3f0c619215609a79e`。全量基准使用 `255db0f` 的 hipDF 4.0 适配库，限制下达后，剩余分片和定向复测均在物理 GPU 0–3 上完成。

## 源码基准覆盖

`BUILD_BENCHMARKS=ON` 构建了 62 个可执行程序，注册 350 组基准。17,841 个参数配置均有结果记录。

| 全量基准结果 | 配置数 |
| --- | ---: |
| 取得计时 | 14,518 |
| 由基准跳过 | 3,151 |
| 运行失败 | 172 |
| 合计 | 17,841 |

计时参数为 `--min-samples 10 --min-time 0.02 --max-noise 5 --timeout 2`，保留基准定义的参数轴。hipBench 可在采样达到时限时输出计时和警告。部分分片另设 480 秒无进度上限。DTK 验证构建对 128 位输入生成、HIPRTC 设备标记和 GCC 13 链接做了适配。

## 两处 I/O 修复

| 原失败配置 | 修复 | 定向复测 |
| --- | --- | --- |
| `CUDFTABLE_READER_NVBENCH`，`FILEPATH`，2 GiB | POSIX 文件读取改用分段 `pread()`，按偏移处理短读和 `EINTR` | 原配置 1/1 取得计时，`CUDFTABLE_TEST` 28/28 通过 |
| `PARQUET_READER_NVBENCH`，`parquet_read_row_selection`，`ROW_GROUPS` | 写入基准输入时显式设置 row group 大小，满足四段读取的前置条件 | 原配置 1/1 取得计时，完整表的行数和列数检查通过 |

Linux 单次 `read()` 最多读取 `0x7ffff000` 字节，2 GiB 的完整读取需要多次系统调用。[Linux read(2)](https://man7.org/linux/man-pages/man2/read.2.html) · [Linux pread(2)](https://man7.org/linux/man-pages/man2/pread.2.html)

## Join 与超时复测

| 全量基准失败原因 | 数量 | 定向复测 |
| --- | ---: | --- |
| Join 显存或 RMM 内存池不足 | 146 | 100 项的单次分配已超过整卡容量。其余 46 项使用原生 `--rmm_mode cuda` 复测，5 项取得计时，41 项仍报显存不足 |
| Sort-Merge Join 设备异常退出 | 4 | 同一分配器设置下，3 项取得计时，1 项返回显存不足。原设备异常的内核根因尚未定位 |
| 超时 | 20 | 大规模 Join 占 19 项，排序占 1 项，保留原始超时结果 |
| I/O 失败 | 2 | 两项均在上面的源码修复后取得计时 |

两处 I/O 修复和 8 个采用直分配的 Join 配置共恢复 10 项。按原始结果与定向复测逐项合并，162 项仍未取得计时。Join 的 8 项复测采用不同分配器，单列保留其运行条件。这次源码变更的验证范围为两个原失败基准和 CUDFTABLE 单测。
