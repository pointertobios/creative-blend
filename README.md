# creative-blend

一个建模、渲染软件，注重高质量、物理可信的渲染画面。建模能力并非核心目标，而是随着开发需求逐步生长出来的。

## 构建

```sh
cargo build
```

## 性能分析

启用 `profile` feature 后，CPU 作用域、帧时间与 GPU 阶段耗时会通过 Tracy 记录：

```sh
cargo run -p cbl-desktop --features profile
```

启动后打开 Tracy Profiler 连接到该进程即可查看；不连接时客户端照常运行，但不记录任何数据。关闭该 feature 时，所有性能分析宏都是空操作，不产生运行时开销。

连接后可以看到：

- 分层 CPU 作用域：世界任务每个 tick 的几何构建与路径追踪提交、相机更新、每帧 GUI 构建与命令处理等。
- 帧时间：每次呈现标记一帧，用于查看帧间隔与卡顿。
- 长任务独立成行：世界任务等注册过的长任务有自己的时间线行，内部作用域不会混进工作线程行。
- GPU 阶段耗时：每块适配器各有一个 GPU 上下文，包含路径追踪的 `gpu.trace.geometry`、`gpu.trace.paths`，以及呈现设备的 `gpu.present`、`gpu.overlay`、`gpu.raster`、`gpu.composite`、`gpu.gui`、`gpu.output`。
