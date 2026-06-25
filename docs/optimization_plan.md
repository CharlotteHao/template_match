# ShapeMatcherEngine 性能优化改进方案

## 结论

DeepSeek 方案的方向是对的：真正的耗时主要在粗搜候选生成、`evaluateCandidate()` 重复评分、金字塔逐层精炼，以及图像/模板缓存不足上。但原方案有三类问题需要修正：

1. **“零精度损失、逐位一致”要求过强。**
   并行化、排序、float 统一、NCC 单遍化都会改变浮点累加顺序，通常不能保证 bitwise 一致。工业上更合理的目标是：最终 `center / angle / score` 在严格容差内一致，并通过固定数据集回归。

2. **部分热点判断不准确。**
   当前 `evaluateCandidate()` 不是每个模型点都算 `sin/cos`，而是每个候选算一次 `sin/cos`。预旋转模型点仍有价值，但收益不是文档中写的 `3-8x`。

3. **部分优化会影响候选召回。**
   粗搜阶段直接删除 `evaluateCandidate()` 很危险，尤其在螺丝孔、圆环、焊盘这种重复结构多的图像上，投票分容易把错误候选排前。正确做法是“先用投票分聚类/截断，再对少量候选做精确评分”，而不是完全删除。

当前代码已经完成的优化：

- 搜索图缓存：`prepareSearchData()` 缓存灰度图、金字塔、梯度图。
- 顶层投票图缓存：`ensureTopVoteImages()` 缓存 edge / cos2 / sin2。
- VoteTemplate 缓存：`voteTemplatesForTopLevel()` 已经按顶层层级懒加载缓存。
- Search ROI：算法层和 UI 层已支持只在图2局部区域查找。
- 结果耗时诊断：输出 prepare / seed / coarse / refine 分段耗时。

所以后续优化应围绕“减少需要精确评分的候选数量”和“加速少量必要评分”，不要靠降低点数、增大 stride、缩小角度步长来换速度。

---

## 优化原则

| 原则 | 说明 |
|---|---|
| 不降低最终精度 | 最终候选仍必须经过完整金字塔评分、灰度一致性、亚像素优化。 |
| 先控候选，再优化单点评分 | 工业图像重复特征多，全图候选爆炸比单次评分慢更常见。 |
| 允许中间排序近似，但必须保留召回 | 粗搜可以用投票分做预筛，但不能让正确候选在进入精炼前被截断。 |
| 每个优化必须有回归指标 | 至少记录 `score`、`center error`、`angle error`、`elapsedMs`。 |
| Release 数据为准 | Debug 版耗时只能用于排查崩溃，不用于性能判断。 |

推荐回归阈值：

| 项 | 建议阈值 |
|---|---|
| 中心偏差 | `<= 0.10 px`，Search ROI 场景允许 `<= 0.20 px` |
| 角度偏差 | `<= 0.05 deg`，复杂重复纹理允许 `<= 0.10 deg` |
| 分数偏差 | `<= 1e-4`；若改变浮点累加顺序，可放宽到 `<= 5e-4` |
| 召回 | 固定测试集必须全部找到目标 |

---

## 推荐实施路线

### P0：粗搜候选重构，先减少无效精确评分

这是当前最应该做的优化。

当前粗搜流程中，每一个超过 `voteMinScore` 的像素位置都会立刻调用一次顶层 `evaluateCandidate()`：

```cpp
const ScoreResult checked = evaluateCandidate(topImage,
                                              topModel,
                                              candidate.center,
                                              candidate.angleDeg,
                                              topMinScore * 0.25);
```

在大图、重复圆孔、焊盘、环形纹理场景下，这会非常慢。改进方案：

1. 第一阶段只用 `voteScore` 写入 `gridBest`，每个空间网格 + 角度桶只保留最高投票候选。
2. 所有角度投票结束后，把 `gridBest` 转成数组。
3. 按 `voteScore` 截断到 `topLimit * 2 ~ topLimit * 4`。
4. 只对这批候选调用顶层 `evaluateCandidate()`。
5. 再进入 `keepDiverseAndStrong()` 和后续金字塔精炼。

这样不是删除精确评分，而是把精确评分从“每个投票像素”推迟到“每个保留下来的网格候选”。最终精度不变，召回风险也比完全删除评分低很多。

预期收益：

- 全图搜索：常见 `2x ~ 6x`。
- 重复结构多的图像：收益更明显。
- Search ROI 场景：仍有收益，但幅度较小。

风险：

- `gridCellSize` 太大可能压掉相邻重复目标。
- 需要保留足够大的 vote 候选池，例如 `topLimit * 4`，再由精确评分收紧。

### P0：Search ROI 工业化

Search ROI 不是“牺牲精度”，而是工业视觉系统的标准策略。HALCON / VisionPro / VisionMaster 都会依赖搜索区域、上一帧位姿、机械坐标或粗定位结果控制候选数量。

当前 UI 已经支持手动框选 Search ROI，后续建议增加：

- 保存上一次匹配位置，下一次自动生成 ROI。
- ROI 外扩比例配置，例如模板外接框 `3x ~ 6x`。
- 若 ROI 内失败，再自动回退到全图或更大 ROI。
- 控制器接口保留全图搜索，但 UI 默认鼓励 Search ROI。

预期收益：

- 大图中从 `5s+` 降到 `0.2s ~ 1.5s` 是合理目标。
- 精度不变，因为最终仍在 ROI 内做完整评分和亚像素优化。

### P0：缓存搜索图 hash，避免每次全图扫描

当前 `match()` 里为了识别“原图自匹配”，会在尺寸相同的情况下调用 `imageHash64(gray)`。对 4024x3036 或 5120x5120 图像，这本身就是一次完整内存扫描。

改进：

- 在 `SearchImageData` 中增加 `grayHash` 和 `hashReady`。
- `prepareSearchData()` 新建缓存时计算一次 hash。
- 缓存命中时直接复用 hash。
- 如果传入的是 Search ROI，通常无需做训练图全图 hash 快捷判断。

预期收益：

- 单次收益有限，但重复点击 Find 时能稳定减少 prepare 前后的隐藏开销。

### P1：`evaluateCandidate()` 安全版/快速版拆分

DeepSeek 的 `bilinearAtUnsafe()` 建议合理，但只应局部使用。

改进：

- 保留当前 `bilinearAt()`，用于边界未知的调用。
- 新增 `bilinearAtUnsafeFloat()`，只在 `evaluateCandidate()` 外层已确认边界后使用。
- `mag / unitX / unitY` 三次采样都走 unsafe 版本。

注意：

- 不能全局替换。
- `grayConsistencyScore()` 使用 uchar 图像采样，有自己的边界逻辑，不能直接套这个函数。

预期收益：

- 通常 `1.1x ~ 1.3x`。
- 风险低，适合作为第一批代码优化。

### P1：模型点排序 + 剩余权重前缀表

DeepSeek 提到 weight 降序，但只排序还不够。当前提前终止每次用：

```cpp
remainingWeight = modelLevel.totalWeight - consumedWeight;
```

如果我们引入 `remainingWeights[i]`，可以减少循环里的累加依赖，也为未来 SIMD/分块评分做准备。

建议：

- `buildLevelModel()` 结束后按 `weight` 降序排序。
- 在 `LevelModel` 中存 `remainingWeights` 或 `prefixWeights`。
- `evaluateCandidate()` 用表查剩余权重。

关于空间排序：

- weight 排序和空间排序目标冲突。
- 当前更建议优先 weight 排序，因为粗筛时提前拒绝负样本更重要。
- 空间排序可以作为未来第二套“full score order”，不要现在同时引入。

预期收益：

- 负样本多时明显。
- 对最终少数真候选收益不大。

### P1：金字塔精炼候选并行化

候选之间相互独立，可以并行。但不要直接用 `push_back + critical`，那会引入锁和不稳定顺序。

推荐实现：

1. 为 `projected` 创建同长度的 `std::vector<std::optional<Candidate>> refinedByIndex`。
2. 用 `cv::parallel_for_` 或 OpenMP 按 index 并行。
3. 每个 index 写自己的结果，无锁。
4. 并行结束后按原 index 收集，再统一 `keepDiverseAndStrong()`。

推荐优先用 `cv::parallel_for_`，因为项目已经依赖 OpenCV，不需要额外引入 TBB 或 QtConcurrent 到算法层。

预期收益：

- 候选较多时 `2x ~ 5x`。
- 候选很少或 Search ROI 很小时收益不明显。

### P2：预旋转模型点，但只用于离散角度阶段

原方案说训练时按 `angleStepDeg` 预旋转全部模型点。需要修正：

- 当前粗搜和中间金字塔精炼存在离散角度，可以缓存。
- 亚像素阶段角度是连续微调，必须保留在线精确计算，否则会影响最终角度精度。
- `evaluateCandidate()` 当前每个候选只算一次 `sin/cos`，不是每个点算一次，所以收益不会有 `3x ~ 8x`。

建议结构：

```cpp
struct RotatedPointBlock {
    double angleDeg;
    std::vector<ModelPoint> points; // x/y/nx/ny 已旋转，weight 不变
};

struct LevelModel {
    ...
    std::vector<RotatedPointBlock> coarseRotations;
};
```

使用范围：

- 粗搜后的顶层候选验证。
- 金字塔中间层离散角度搜索。
- 不用于最终 `refineSubpixel()` 的角度抛物线采样。

预期收益：

- 中等收益，主要减少 per-point 旋转乘法。
- 实现复杂度中等。

### P2：SoA/分块布局，不急于全量 SIMD

SoA 方向合理，但原方案过于乐观。`evaluateCandidate()` 的瓶颈不只是模型点内存布局，还有图像上随机双线性采样；SIMD 会遇到 gather 和边界分支问题。

建议先做“轻量分块布局”而不是一次性大改：

```cpp
struct ModelPointBlock {
    std::array<float, 8> x;
    std::array<float, 8> y;
    std::array<float, 8> nx;
    std::array<float, 8> ny;
    std::array<float, 8> weight;
};
```

这样比完全 SoA 更容易保持现有代码可读性，也方便未来 SIMD。

短期不建议直接写 SSE/AVX：

- Windows/MSVC 下维护成本高。
- OpenCV 编译已启用底层优化，算法层先把候选数降下来更划算。

### P3：灰度一致性和亚像素微优化

`grayConsistencyScore()` 只对最终少量候选运行，目前不是主瓶颈。两遍 NCC 数值更稳定，单遍公式虽然代数等价，但在浮点中不保证逐位一致，也可能在低纹理区域放大消差误差。

建议：

- 暂不改 NCC 两遍实现。
- 只有在诊断显示 `grayConsistencyScore()` 明显占比时，再做单遍统计，并用 double 累加。

`refineSubpixel()` 也不建议按原方案复用位移后的 center score。位移后的中心已经变化，复用会改变角度抛物线拟合结果。可以做的低风险优化只有：

- 把 7 次评分的结果结构化，避免重复构造临时对象。
- 保持每个采样点都真实调用 `evaluateCandidate()`。

### 不建议做：float 全链路统一

当前模型点存储是 float，但中心、角度、累分使用 double。这是比较合理的折中。

不建议把内部计算全部改成 float：

- 对亚像素角度和中心拟合不友好。
- 分数阈值附近可能出现边界翻转。
- 与“工业级精度优先”的目标冲突。

可以保留：

- 坐标/法向存储用 float。
- 坐标变换和累分用 double。
- 最终结果用 double。

---

## 调整后的实施批次

| 批次 | 优化项 | 预期收益 | 风险 | 建议 |
|---|---|---:|---|---|
| 第 1 批 | 粗搜 vote 先聚类，再少量 evaluateCandidate | 2x~6x | 中 | 最优先 |
| 第 1 批 | Search ROI 自动化、上一次位姿 ROI | 3x~20x | 低 | 工业项目必须做 |
| 第 1 批 | 搜索图 hash 缓存 | 1.05x~1.2x | 低 | 顺手做 |
| 第 2 批 | bilinearAtUnsafe 快速采样 | 1.1x~1.3x | 低 | 可快速落地 |
| 第 2 批 | weight 排序 + remainingWeights | 1.2x~2x | 低 | 配合提前拒绝 |
| 第 3 批 | 精炼候选并行化 | 2x~5x | 中 | 候选多时收益大 |
| 第 3 批 | 离散角度预旋转缓存 | 1.3x~2.5x | 中 | 不用于最终亚像素 |
| 第 4 批 | SoA/分块布局 | 1.2x~2x | 中高 | 等前面做完再考虑 |
| 暂缓 | NCC 单遍化、float 全链路、normalizeAngle 微优化 | 微 | 中 | 不优先 |

---

## 推荐下一步

下一步建议先实现第 1 批：

1. 重构粗搜候选生成：投票阶段只维护 `gridBest`，不立即精确评分。
2. 对 `gridBest` 截断后再调用顶层 `evaluateCandidate()`。
3. 保留足够候选池，确保重复圆孔场景不漏目标。
4. 用以下数据回归：
   - `rotated_15deg/data_1_rot_015.bmp` -> `data_1_rot_030.bmp`
   - 光伏螺丝定位 `1.bmp` -> `3.bmp`
   - 原图自匹配
   - Search ROI 和全图两种模式

通过标准：

- 旋转图 Release 仍保持 `score≈0.9989`、角度误差约 `0.07 deg`。
- 光伏图全图搜索耗时明显下降；Search ROI 下应进入 `0.2s~1.5s` 区间。
- 不再出现访问冲突或弹窗。

这批完成后，再做 `bilinearAtUnsafe` 和 `remainingWeights`。这样收益最稳，代码风险也最低。
