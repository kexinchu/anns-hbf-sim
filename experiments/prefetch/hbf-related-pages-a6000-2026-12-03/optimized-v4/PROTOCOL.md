# v4：保持规则的实现优化与无插桩延迟

固定10M/200D/FP32、degree64、4KiB页3条记录、beam128、width64、centroid规则extra16；数据/页布局/entry points/精度与v3不变。

实现对照：v0原单CTA选页；v1八分片top256+精确合并；v2在v1之上通过GPU条件图在prepare判定done时不执行后续节点。宽展开同样比较v0/v2。tile=0、512、1024，分别对应整轮读取或双stream、两tile在途的读取/计算流水。共15个配置。

无插桩计时：每配置预热3次，9个交错重复，配置顺序固定seed随机；查询80:112用于配置选择，112:176用于报告。wall从init_query提交前到最终答案D2H完成，含host控制、termination、launch与同步，不含索引构建、Graph构建/上传、结果序列化。计时Graph不含计时event和trace读回；流水保留禁用计时的依赖event，这是运行所需同步。

另外单独运行profile，采集页trace和gather/compute分段时间用于HBF模型。profile wall不得用于报告GPU整体延迟。验证所有重复的答案/round/page counts，以及不同版本、tile的逐轮页集合与最终答案。测试数据复用仅用于已固定语义的实现优化，不声称新的泛化算法收益。

HBF模型沿用已差分验证的有限QD、bank与link事件模型。假设20us、3TB/s；报告QD256/512banks及QD16384/32768banks两种配置，并检查3us/50us高并发敏感性。最多两个tile buffer在途，下一搜索轮地址必须等当前frontier/metadata；不使用未来trace信息提前发起下一轮。

模型公式：无插桩resident wall - 独立profile的最早resident gather/compute流水时间 + HBF服务/compute流水时间。负residual视为校验失败而非截零。分阶段event扰动、GDDR6功能后端、未校准HBF时延/银行映射是模型局限；GPU实测与HBF模拟分表。HBF模拟不等于实测HBF，GPU resident测量也不是大于GPU显存的数据服务。

配置只用tune选择，分别报告同tile同实现配对和每family的tune-selected held-out值；宽展开享有同样的条件终止和流水选项，不只优化关联路线。

## 第一轮后追加的判别检查

第一轮15配置的无插桩结果中，8分片收益约27us/query，条件图开销抵消收益。加入v3轻量终止版本：保持原Graph，shard、合并、centroid与append kernels在done时全CTA一致返回；保留kernel launch成本，不声称零开销。所有family/tile重新交错比较，共21配置；9次无插桩重复不变。

第一轮独立profile在一个tune点(tile512/普通宽展开/v0/query101)产生-2.948us的模型残差。该HBF分析失败，原数据保存在first_pass。后续所有配置使用3次独立profile，对每个对应wave/tile的gather/compute时间取中位，并核对3条路径一致，处理单次计时扰动；不调整HBF参数、不截零、不选择性删除查询。若仍出现负残差，继续标记模型不可用。
