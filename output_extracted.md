湖州市科技计划项目可行性报告及经费概算

编写提纲

> **重要提示：**
> 
> 1、申报除自然科学资金以外其他类别的市级科技计划项目的，请务必认真编写本材料，并作为附件上传；
> 
> 2、**请勿**自行删除或更改本提纲规定的标题及子标题，各标题规定的内容应填写完整；
> 
> 3、编写内容应当**回避**项目申报单位和项目负责人、成员相关的信息，文件名也不得含有应当回避的信息，比如文件名不得命名为“姓名.doc”等；
> 
> 4、申报项目时违反以上三点，形式审查不予通过；
> 
> 5、经费概算科目说明请参考附件1湖州科技计划项目申请表。

一、项目可行性报告

题目：基于人工智能和全视野数字病理切片分析验证结直肠癌临床病理特征并探索免疫微环境和精准治疗策略

**（一）立项的背景和意义。**

结直肠癌是最常见的恶性肿瘤之一，也是世界上癌症相关死亡的第二大原因，其发病率呈逐年递增趋势，严重威胁人类健康<sup>\[1\]</sup>。统计数据表明，在我国恶性肿瘤的发病率中居第三位（28.20/10万）,病死率居第五位（13.61/10万），全球则约有1.85亿结直肠癌患者，有193万/年新发病例和93万人/年死亡病例<sup>\[2,3\]</sup>。近几十年来，随着结直肠癌高危人群筛查的普及和肠镜等检查手段的广泛开展,早期、体积较小的结直肠癌诊断率逐渐得到提高,同时其内镜下切除疗效确切。而对于内镜下非治愈性切除、体积较小、多原发、术后复发等结直肠癌，完全的手术根治性切除仍然是治疗的基石。这对患者的身心健康和经济状况都造成了极大的负担。因此，我们必须进一步研究其生物学机制并开发新的精准治疗策略来解决这一问题。

近些年来，癌症的免疫疗法改变了传统的癌症治疗方式，如应用免疫检查点抑制剂（ICIs）治疗。有研究证明免疫治疗已在微卫星不稳定性/高DNA错配修复缺陷（MSI-H／dMMR）的结直肠癌患者中显示出疗效 <sup>\[4\]</sup>。但是MSI患者占全部结直肠癌患者的5％，而占95％的微卫星稳定（MSS/pMMR）的普通人群结直肠癌患者基本对以ICIs为主的单一免疫治疗不敏感或者无法获的长期缓解，即“冷肿瘤”。改变MSS结肠癌患者的肿瘤微环境为“热肿瘤”，可从中寻找治疗的突破点，使MSS结直肠癌患者在免疫治疗中获益<sup>\[5\]</sup>。然而，这通常很难在临床上应用：高度异质性问题导致全癌免疫信息大量损失，造成免疫评估不当，与肿瘤预后关联错位，治疗策略选择失策。主要限制因素还是对转录组数据分析的样本量要求。转录组学的高准确性分析通常依赖于足够的样本量，而收集大量的临床病人样本通常很难实施。因此，迫切需要一种更快捷、经济的方法打破这一困境。

近年来，计算病理研究证实，深度学习能够从常规苏木精-伊红（H\&E）染色全视野数字病理切片（WSI）中学习与微卫星不稳定性（MSI）相关的形态信号。早期研究在TCGA及独立队列中完成了概念验证，后续多中心研究进一步显示，扩大患者数量、采用弱监督学习并进行跨中心测试可明显提高模型的稳定性<sup>\[10-17\]</sup>。但现有证据支持的临床定位主要是高敏感度预筛或分诊，模型结果仍需经MMR免疫组织化学（IHC）、MSI-PCR或经验证的NGS方法确认，不能据此独立决定免疫治疗。

本项目拟以TCGA-COAD/READ诊断性WSI作为开发队列，以本院连续病例作为一次性、锁定后的独立外部测试队列，构建患者级MSI-H/dMMR预测模型。模型采用病理预训练特征与注意力多实例学习进行切片级及患者级聚合，系统评价判别能力、校准度和跨域泛化能力；在此基础上，使用完全交叉拟合的患者级预测分数探索其与转录组免疫特征及多重免疫荧光结果的关联。该部分定位为探索性生物学验证，不将相关性外推为治疗反应预测或免疫逃逸的因果机制。

**（二）国内外研究现状和发展趋势。**

一、肿瘤微环境：肿瘤分“热冷”，免疫治疗喜欢“热环境”

肿瘤免疫微环境（TME）：指肿瘤细胞周围的免疫细胞和免疫调节分子的复杂网络，它们与肿瘤细胞相互作用，影响肿瘤的生长、浸润和转移。TME由周围的间质细胞（如免疫细胞、成纤维细胞、内皮细胞及脂肪细胞）、各种免疫因子、细胞外基质（ECM）等组成（图表1）。

肿瘤可以改变其微环境，而微环境可以影响肿瘤的生长和扩散。根据TME的特点，可以将癌症分为“免疫热肿瘤”和“免疫冷肿瘤”。免疫热肿瘤的特点主要体现在浸润性免疫细胞的富集和免疫学分子特征的激活，而免疫冷肿瘤往往缺乏浸润性免疫细胞。越来越多的研究表明，免疫疗法，如ICIs抑制剂治疗，对处于炎性TME的“免疫热肿瘤”更有利。了解肿瘤免疫微环境的特征和机制对于提高肿瘤免疫治疗的效果和精准度有重要意义<sup>\[6\]</sup>。

![](media/image1.png)

二、结直肠癌的免疫治疗挑战：如何转“冷”变“热”

结直肠癌（CRC）作为发病率和致死率世界前三的恶性肿瘤，发病率逐年上升并且部分结直肠癌初诊为晚期，因晚期肿瘤治疗替代方案很少，给临床治疗带来了挑战。微卫星不稳定（MSI）是由于错配修复（MMR）蛋白功能缺陷，导致机体对蛋白表达的不稳定或表达异常等情况的修复能力减弱。MSI是结直肠癌发生发展一个重要机制，其导致肿瘤细胞内基因突变，形成大量新的抗原，来增加机体的免疫识别和免疫应答，产生对肿瘤的抑制状态，其TME对于抗肿瘤起着重要的作用。幸运的是，已有研究证明免疫治疗在MSI-H／dMMR结直肠癌患者中显示出疗效，如程序性细胞死亡-1（PD-1）阻断抗体， FDA已批准免疫抑制剂用于高/DNA错配修复缺陷（MSI-H／dMMR）的结直肠癌患者。

MSI-H／dMMR的结直肠癌患者是结直肠癌免疫治疗的主要获益人群，而MSS/pMMR结直肠癌患者对单一药物免疫治疗的敏感性不高，肿瘤微环境作为肿瘤监测和免疫逃逸发生部位，对结直肠癌的发生发展和预后密切相关，有研究表明不同免疫细胞亚群对结直肠癌细胞的功能调控存在差异,结直肠癌免疫微环境中免疫细胞亚群的构成差异影响患者的生存预后。现今国内外临床研究方向和热点主要聚焦于两个方面：一是将免疫治疗与传统化疗、靶向或局部治疗联合应用,以期调节微卫星稳定型（MSS）结直肠癌的免疫微环境,尝试将“冷肿瘤”转变为“热肿瘤”（图表2）,从而提高对免疫治疗的有效性。**另一方面是研究肿瘤免疫微环境中免疫细胞水平，肿瘤诱导的免疫活化和抑制之间是否平衡；掌握患者免疫储备，辅助判断治疗方案；判断感染情况，预警PD-1、CAR-T治疗引发的CRS，及早干预，避免加重。鉴别细胞因子风暴不同阶段SIRS/CARS/MARS，精准指导干预；监测肿瘤患者治疗效果，及时发现复发<sup>\[7,8\]</sup>。**

然而，肿瘤免疫机制极为复杂，虽然分子生物学有长足发展，但是肿瘤免疫领域仍有大量未知内容，肿瘤在免疫编辑的作用下，其肿瘤免疫状态表现出明显的时间异质性和空间异质性。分析肿瘤免疫微环境的组成需要大量算力。

![](media/image3.png)

三、人工智能与免疫微环境：高通量助力数据分析

2019年，Kather等首次证明可从常规H\&E WSI直接预测胃肠道肿瘤的MSI状态，并在结直肠癌独立队列中获得患者级AUROC 0.84，说明MSI相关形态信号具有跨队列可重复性<sup>\[10\]</sup>。随后Echle等在8836例结直肠癌的国际多队列研究中，以6406例进行开发、771例进行独立外部测试，开发队列AUROC为0.92，颜色标准化后的外部AUROC为0.96；该研究同时表明，在少数类终点中除AUROC外还必须报告AUPRC和固定高敏感度工作点的特异度<sup>\[11\]</sup>。

WSI具有十亿像素量级，而MSI标签通常仅在患者或切片层面获得，因此不能将所有图块简单赋予患者标签后随机划分。多实例学习将一张切片视为由多个图块组成的“包”，通过注意力聚合学习少量高信息区域，能够在不要求逐图块标注的情况下完成切片分类。CLAM等弱监督方法为此提供了成熟框架<sup>\[12\]</sup>；近期病理基础模型可通过大规模自监督预训练提供更适合病理图像的冻结特征，在小标注队列中比从零训练大型CNN更可行<sup>\[18\]</sup>。

跨中心域偏移仍是临床转化的核心限制。Yamashita等的模型从内部AUROC 0.93降至外部0.78<sup>\[13\]</sup>；Jiang等采用域适配与MIL后，在手术标本外部队列获得约0.85的AUROC，而活检仅约0.77<sup>\[14\]</sup>。Guo等的Swin Transformer在跨研究外部测试中获得AUROC 0.90<sup>\[15\]</sup>；Wagner等在16个队列、超过13000例患者中使用Transformer聚合，提高了跨中心及切除标本到活检的泛化能力<sup>\[16\]</sup>。Saillard等对600例连续病例进行盲法、双扫描仪测试，取得0.96-0.98的敏感度但特异度约0.46，进一步说明该类模型更适合作为预筛工具<sup>\[17\]</sup>。

因此，本项目不再采用图块级随机划分、单一Inception V3端到端训练或目标检测框作为主要方案，而采用“患者级数据治理—统一物理分辨率质控—病理预训练编码器—注意力多实例聚合—锁定外部测试”的技术路线。近期中国多中心研究显示，特征型MIL在充分数据与严格外部验证下可取得较高性能，但仍需独立复现<sup>\[19\]</sup>。研究全过程将依据CLAIM 2024和TRIPOD+AI报告数据流、模型选择、性能与不确定性<sup>\[22,23\]</sup>。

参考文献

\[1\] Siegel R L, Miller K D, Fuchs H E, et al. Cancer statistics, 2022\[J\]. CA Cancer J Clin, 2022, 72(1): 7-33.

\[2\] Liu XY, Kang B, Cheng YX, et al. The short-term and oncologic outcomes of younger VS older colorectal cancer patients undergoing primary surgery: a propensity score matching analysis\[J\]. BMC Cancer, 2022, 22(1): 153. doi:10.1186/s12885-022-09246-4.

\[3\] Sung H, Ferlay J, Siegel RL, et al. Global Cancer Statistics 2020: GLOBOCAN Estimates of Incidence and Mortality Worldwide for 36 Cancers in 185 Countries\[J\]. CA Cancer J Clin, 2021, 71(3): 209-249. doi:10.3322/caac.21660.

\[4\] Bi F, Dong J, Jin C, et al. Iparomlimab (QL1604) in patients with microsatellite instability-high (MSI-H) or mismatch repair-deficient (dMMR) unresectable or metastatic solid tumors: a pivotal, single-arm, multicenter, phase II trial\[J\]. J Hematol Oncol, 2024, 17(1).

\[5\] Ooki A, Shinozaki E, Yamaguchi K. Immunotherapy in Colorectal Cancer: Current and Future Strategies\[J\]. Journal of the Anus, Rectum and Colon, 2021, 5(1): 11-24.

\[6\] Harris M A, Savas P, Virassamy B, et al. Towards targeting the breast cancer immune microenvironment\[J\]. Nat Rev Cancer, 2024, 24(8): 554-577.

\[7\] Abushukair H, Ababneh O, Zaitoun S, et al. Primary and secondary immune checkpoint inhibitors resistance in colorectal cancer: Key mechanisms and ways to overcome resistance\[J\]. Cancer Treat Res Commun, 2022, 33: 100643.

\[8\] Ding K, Mou P, Wang Z, et al. The next bastion to be conquered in immunotherapy: microsatellite stable colorectal cancer\[J\]. Front Immunol, 2023, 14: 1298524.

\[9\] Kavitha M S, Gangadaran P, Jackson A, et al. Deep Neural Network Models for Colon Cancer Screening\[J\]. Cancers (Basel), 2022, 14(15).

\[10\] Kather JN, Pearson AT, Halama N, et al. Deep learning can predict microsatellite instability directly from histology in gastrointestinal cancer\[J\]. Nat Med, 2019, 25: 1054-1056. doi:10.1038/s41591-019-0462-y.

\[11\] Echle A, Grabsch HI, Quirke P, et al. Clinical-Grade Detection of Microsatellite Instability in Colorectal Tumors by Deep Learning\[J\]. Gastroenterology, 2020, 159(4): 1406-1416.e11. doi:10.1053/j.gastro.2020.06.021.

\[12\] Lu MY, Williamson DFK, Chen TY, et al. Data-efficient and weakly supervised computational pathology on whole-slide images\[J\]. Nat Biomed Eng, 2021, 5: 555-570. doi:10.1038/s41551-020-00682-w.

\[13\] Yamashita R, Long J, Longacre T, et al. Deep learning model for the prediction of microsatellite instability in colorectal cancer: a diagnostic study\[J\]. Lancet Oncol, 2021, 22(1): 132-141. doi:10.1016/S1470-2045(20)30535-0.

\[14\] Jiang W, Mei WJ, Xu SY, et al. Clinical actionability of triaging DNA mismatch repair deficient colorectal cancer from biopsy samples using deep learning\[J\]. EBioMedicine, 2022, 81: 104120. doi:10.1016/j.ebiom.2022.104120.

\[15\] Guo B, Li X, Yang M, et al. Predicting microsatellite instability and key biomarkers in colorectal cancer from H\&E-stained images: achieving state-of-the-art predictive performance with fewer data using Swin Transformer\[J\]. J Pathol Clin Res, 2023, 9(3): 223-235. doi:10.1002/cjp2.312.

\[16\] Wagner SJ, Reisenbüchler D, West NP, et al. Transformer-based biomarker prediction from colorectal cancer histology: A large-scale multicentric study\[J\]. Cancer Cell, 2023, 41(9): 1650-1661.e4. doi:10.1016/j.ccell.2023.08.002.

\[17\] Saillard C, Dubois R, Tchita O, et al. Validation of MSIntuit as an AI-based pre-screening tool for MSI detection from colorectal cancer histology slides\[J\]. Nat Commun, 2023, 14: 6695. doi:10.1038/s41467-023-42453-6.

\[18\] Chen RJ, Ding T, Lu MY, et al. Towards a general-purpose foundation model for computational pathology\[J\]. Nat Med, 2024, 30: 850-862. doi:10.1038/s41591-024-02857-3.

\[19\] Feng X, Yin W, Ye Q, et al. Deepath-MSI: a clinic-ready deep learning model for microsatellite instability detection in colorectal cancer using whole-slide imaging\[J\]. npj Precis Oncol, 2025, 9: 302. doi:10.1038/s41698-025-01094-2.

\[20\] Macenko M, Niethammer M, Marron JS, et al. A method for normalizing histology slides for quantitative analysis\[C\]//2009 IEEE International Symposium on Biomedical Imaging. 2009: 1107-1110. doi:10.1109/ISBI.2009.5193250.

\[21\] Ilse M, Tomczak JM, Welling M. Attention-based Deep Multiple Instance Learning\[C\]//Proceedings of the 35th International Conference on Machine Learning. PMLR, 2018, 80: 2127-2136.

\[22\] Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update\[J\]. Radiol Artif Intell, 2024, 6(4): e240300. doi:10.1148/ryai.240300.

\[23\] Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods\[J\]. BMJ, 2024, 385: e078378. doi:10.1136/bmj-2023-078378.

**（三）项目主要研究开发内容、技术关键及主要创新点。**

1.研究内容

针对结直肠癌MSI-H/dMMR筛查仍依赖额外检测的问题，本项目拟开发一个基于常规H\&E WSI的患者级弱监督预测模型。首先，从GDC获取TCGA-COAD/READ诊断性WSI并建立可追溯的患者级标签与数据清单；其次，使用病理预训练编码器和注意力多实例学习构建模型，在患者级嵌套交叉测试中完成模型选择、校准和阈值锁定；随后，在不参与任何调参的本院连续病例中进行独立外部测试。主要目标是评价MSI-H/dMMR预筛模型的判别、校准与跨域稳健性，标准IHC/PCR/NGS仍为确认依据。模型的交叉拟合分数与转录组免疫特征、多重免疫荧光之间的关系作为探索性次要目标。

具体内容为下：

（1）数据来源、患者级标签与数据冻结

1）通过GDC API检索TCGA-COAD和TCGA-READ项目的开放获取Diagnostic Slide（SVS）文件，保存查询JSON、GDC数据发布版本和日期、file\_id、file\_name、MD5、case\_id、case submitter\_id、sample/portion/slide层级元数据及下载manifest。最终分别报告WSI数、唯一患者数、获得合格标签的患者数、QC后患者数及每项排除原因，不以“图片份数”代替样本量。

2）建立独立的患者级标签表。主要终点定义为MSI-H/dMMR（阳性）与MSS/pMMR（阴性）；记录原始检测结果、检测方法、来源版本及冲突处理。主分析排除MSI-L、结果不确定、标签缺失以及“高突变但无MSI检测结果”的病例；将MSI-L并入非MSI-H仅作为预设敏感性分析。本院以四蛋白MMR-IHC或经验证的MSI-PCR/NGS为参考标准，结果冲突时由预先规定的流程复核。

（2）WSI质控与标准化预处理

1）建立患者—标本—组织块—切片—图块五级数据结构。同一患者的全部切片始终进入同一数据分区；通过GDC MD5识别完全重复文件，并以缩略图相似性检查重扫或近重复图像。记录FFPE/冰冻类型、扫描仪、倍率、每像素微米数（MPP）、染色批次及年份。排除无法读取、严重失焦、折叠、墨迹、组织或肿瘤不足的切片，并保留病例流图。

2）在低倍图像上生成组织掩膜，于20×等效分辨率（约0.5 μm/px）提取224×224或256×256像素非重叠图块，过滤低组织占比、明显模糊和伪影图块。每例限制最大图块数并采用患者均衡抽样，避免组织面积较大的患者在训练中获得不成比例的权重。主分析采用组织级弱监督学习，病理医师粗粒度肿瘤ROI作为预设敏感性分析。

3）训练阶段仅在开发数据上实施旋转、翻转及HED/HSV染色增强。Macenko颜色标准化以训练集模板完成，并与“仅染色增强”和“增强+标准化”进行消融比较<sup>\[20\]</sup>；不得使用本院外部测试切片选择颜色模板或任何预处理参数。

（3）病理预训练特征与弱监督多实例学习

1）主要方案使用冻结的病理自监督编码器提取图块特征，优先采用许可证允许且版本可追溯的UNI模型<sup>\[18\]</sup>；以ImageNet预训练ResNet50特征加均值池化作为基线，并记录模型名称、权重哈希、输入归一化方法及预训练数据是否可能包含TCGA。若存在预训练数据污染风险，将采用不含TCGA的编码器进行敏感性分析。

2）采用门控注意力多实例学习或预先固定版本的CLAM聚合图块特征<sup>\[12,21\]</sup>，形成图块→切片→患者的两级概率。多张切片患者的切片概率在患者层面再次聚合。模型输出为患者级MSI-H/dMMR概率及用于质控和假设生成的注意力热图；不输出与任务不匹配的“良恶性预测框”，也不把注意力区域解释为真实病灶边界或因果机制。

3）类别不平衡仅在训练折内处理，采用患者级加权二元交叉熵和患者均衡采样；focal loss仅作为预设敏感性分析。通过内层交叉验证选择学习率、权重衰减、注意力维度、每例图块数和早停轮次，候选模型使用完全相同的患者折与随机种子进行比较，并保留均值池化、ImageNet编码器及颜色处理的消融结果。

（4）患者级内部测试、模型锁定与独立外部测试

1）开发阶段采用按case\_id分组、按MSI状态及COAD/READ分层的嵌套五折交叉测试。外层折产生完全out-of-fold患者级预测，内层折用于调参与早停；严禁图块级或切片级随机拆分。另进行按组织来源中心（TSS）留一和扫描条件分层的敏感性分析，审计模型是否学习中心、扫描仪或染色批次等捷径。

2）主要指标为患者级AUROC及95%置信区间；同时报告AUPRC、Brier score、校准截距/斜率、校准曲线，以及敏感度、特异度、PPV、NPV、F1和混淆矩阵。使用患者级分层bootstrap估计置信区间并进行配对模型比较。在内部out-of-fold结果上预设约95%敏感度的预筛工作点，完成温度缩放、模型权重和阈值锁定后，才在本院队列进行一次性盲法外部测试。

3）本院病例不得参与模型、颜色模板、阈值或校准参数选择。外部测试按切除/活检、肿瘤部位、分期、性别、年龄、扫描仪和年份报告亚组结果与置信区间；所有预测失败和缺失病例均纳入病例流图。代码、数据manifest、配置、软件版本、随机种子和模型权重均以哈希冻结，按CLAIM 2024及TRIPOD+AI完整报告<sup>\[22,23\]</sup>。

（5）肿瘤免疫微环境的探索性关联分析

1）仅使用TCGA外层交叉测试产生的out-of-fold患者级AI连续分数，与RNA-seq推导的ESTIMATE、MCP-counter、ssGSEA及预设免疫基因签名进行关联分析；调整真实MSI状态、分期、年龄、性别、肿瘤部位及可获得的批次因素，并采用Benjamini-Hochberg方法控制多重比较的假发现率。bulk RNA推断结果不被表述为真实细胞计数或空间分布。

2）在本院预设有限的多重免疫荧光标志物面板、细胞表型和空间终点，病理判读者对AI分数盲法；比较AI连续分数、注意力高低区域与免疫细胞密度/邻近关系。若图像无法可靠配准，则只进行切片或患者层面的相关分析，不声称逐像素空间投射。

3）上述分析用于验证形态学信号与免疫微环境是否存在可重复关联并生成后续实验假设。TCGA缺乏适合本研究的免疫治疗疗效终点，因此本项目不以当前数据直接预测ICI、化疗或靶向治疗获益，也不将相关性解释为免疫逃逸的因果机制。

2.技术关键：

（1）患者级数据治理与弱监督建模：

WSI只有患者或切片级MSI标签，技术关键是严格保持患者层级并避免伪重复。研究以case\_id为不可拆分分组键，采用病理预训练编码器和门控注意力MIL完成图块、切片和患者三级聚合；冻结编码器可降低小样本过拟合和算力需求，患者均衡采样可防止大切片主导损失。模型输出患者级概率及注意力热图，主要用途限定为研究性预筛。

（2）域偏移控制与锁定外部测试：

本院与TCGA在人群、制片、染色和扫描仪方面存在系统差异。研究通过统一物理分辨率、训练期染色增强、颜色标准化消融、中心/扫描仪捷径审计及TSS留一测试评价跨域稳健性。最终模型、校准参数和高敏感度阈值在外部测试前全部冻结，本院连续病例只进行一次性盲法测试；如使用本院标签重新校准或微调，必须作为独立的模型更新分析报告。

（3）交叉拟合分数与免疫微环境的探索性验证：

转录组分析仅使用完全out-of-fold的AI连续分数，预设免疫签名和协变量并控制FDR；本院多重免疫荧光采用有限标志物面板和盲法判读。该设计用于评估AI形态学信号在真实MSI状态之外是否仍与免疫浸润相关，避免使用训练内分数造成循环论证，也避免把bulk RNA推断或注意力热图误写为空间真值、治疗反应或因果机制。

3.创新点：

（1）病理全层切片图像特征与AI进行融合，亚型划分、基因信息预投射

（2）通过多组学对全癌免疫特征进行分析，克服传统评估方法的低通量信息问题，提高评估效率。

（3）判读、验证深度学习数据处理结果，解释部分免疫耐受的分子机制及靶点。

**（四）项目预期目标（主要技术经济指标、社会效益、技术应用和产业化前景以及获取自主知识产权的情况）。**

（1）研究目标：

本项目针对结直肠癌难以全自动精准检测分类与免疫微环境检查困难等问题,深度挖掘病理图像信息,为临床精准诊疗提供辅助工具,主要包括以下研究目标:

1）构建可追溯的患者—标本—切片—图块标准化数据库，完成TCGA-COAD/READ WSI、临床及分子标签的数据冻结、质量控制和泄漏审计。

2）建立病理预训练特征与注意力多实例学习相结合的患者级MSI-H/dMMR预筛模型，完成嵌套患者级内部测试、校准、阈值锁定和本院独立外部测试，量化其判别能力、校准度及跨中心稳健性。

3）使用交叉拟合AI连续分数探索其与转录组免疫签名及本院多重免疫荧光终点的关联，为后续机制研究生成可检验假设；不将本阶段结果外推为标准检测替代、治疗反应预测或因果机制证据。

（2）技术目标：

1）在省级及以上期刊发表论文1 篇及以上

2）中青医师通过研究掌握研究方法，培养主治医师1 名。

**（五）项目实施方案、技术路线、组织方式与课题分解。**

1.研究方案

（1）数据收集和预处理：

在本实验中，训练队列所使用的数据集由 TCGA 数据库获取，这是一个由多国科学家参与的为癌症多组学研究提供上传、搜索、查看和下载癌症相关数据的在线平台。使用gdc-client工具在TCGA数据库（https://portal.gdc.cancer.gov）下载Diagnostic Slide（结直肠癌，625份图片），在去除低质量的病理图像后纳入样本作为训练队列。全视野数字病理切片被下载用于识别。同时下载收集切片对应的临床、转录组资料，建立标准化的数据库，获取全层切片病理多组学信息

开发队列来自TCGA-COAD/READ。使用GDC API按项目、Diagnostic Slide、SVS和开放权限检索并冻结manifest，同时下载临床和分子元数据。以GDC case\_id作为患者唯一分组键，建立包含原始MSI/MMR结果、检测方法、协调后标签、文件MD5及QC状态的数据字典。最终以患者数而非WSI或图块数作为统计样本量，并绘制检索、标签匹配、质量排除和最终入组的病例流图。本院队列按预设日期范围连续纳入，模型开发人员与参考标准判读人员相互盲法。

（2）WSI质控、图块提取与特征编码

1）检查SVS可读性、金字塔层级、MPP、组织面积、扫描仪及FFPE/冰冻类型，自动筛除低组织占比、失焦、折叠、墨迹和盖玻片边缘，并由两名具有5年以上资历的病理医师对排除及边界病例进行盲法复核。完全重复切片按MD5去重，近重复或重扫切片以缩略图相似性审计。

2）在低倍层生成组织掩膜，并按约0.5 μm/px提取224×224或256×256像素图块；每位患者先均衡抽取切片，再在切片内抽取图块，限制每例最大图块数。训练期实施几何及染色增强，Macenko标准化仅使用训练折模板并作为消融因素<sup>\[20\]</sup>。所有切片和图块继承患者分区，禁止图块随机跨折。

3）使用冻结的病理自监督编码器提取图块embedding，主要采用可追溯版本的UNI<sup>\[18\]</sup>，并设置ImageNet ResNet50均值池化基线。特征按切片保存，同时记录坐标、组织比例、QC标志、编码器版本和权重哈希，避免每次训练重复读取WSI并保证结果可复现。

（3）模型训练、内部测试、校准与锁定

1）采用门控注意力MIL/CLAM将图块特征聚合为切片概率，再聚合为患者概率<sup>\[12,21\]</sup>。训练损失为患者级加权二元交叉熵，使用患者均衡采样。以case\_id分组、MSI状态及COAD/READ分层实施嵌套五折交叉测试；内层选择超参数和早停轮次，外层仅生成out-of-fold评价结果。

2）比较均值池化、ImageNet编码器、病理编码器、颜色标准化及有/无病理ROI等预设模型和消融项。所有候选模型使用相同折、相同随机种子及患者级配对bootstrap进行比较；不根据本院数据选择模型。另以TSS、扫描倍率和FFPE/冰冻类型进行留一或分层敏感性分析，并训练中心/扫描仪判别器审计非生物学捷径。

3）基于内部out-of-fold预测拟合温度缩放参数并预设约95%敏感度的预筛阈值。确定主要模型后冻结代码版本、依赖环境、manifest、预处理参数、模型权重、校准参数和阈值；仅在冻结完成后启动本院一次性独立外部测试。

（4）本院独立外部测试与结果可视化

1）本院以四蛋白MMR-IHC或经验证的MSI-PCR/NGS为参考标准，IHC与分子结果冲突时按预设规则复核。主要报告患者级AUROC及95%CI，并报告AUPRC、Brier score、校准截距/斜率、敏感度、特异度、PPV、NPV、F1和混淆矩阵；按切除/活检、部位、分期、年龄、性别、扫描仪和年份进行带置信区间的亚组分析。

2）结果以患者级风险概率、校准图、ROC/PR曲线及注意力热图呈现。病理医师盲法审阅高/低注意力图块中的肿瘤浸润淋巴细胞、黏液、低分化及坏死等形态，分析错误和伪影来源。注意力图仅用于质控与可解释性探索，不作为病变框、空间细胞真值或因果证据。

（5）肿瘤免疫微环境的探索性分析

1）在TCGA中仅使用外层交叉测试的患者级out-of-fold连续分数，与ESTIMATE、MCP-counter、ssGSEA及预设免疫基因签名关联；调整真实MSI状态和临床协变量，使用Benjamini-Hochberg方法控制FDR。检验AI分数在真实MSI状态之外是否仍提供免疫微环境信息，避免仅重复已知的MSI-TME关联。

2）本院多重免疫荧光预设标志物、细胞表型、肿瘤区/间质区及邻近关系等有限终点，盲法比较AI连续分数和免疫细胞密度或空间指标。只有在可靠配准条件下才进行区域级比较，否则限定为切片或患者级相关分析。

3）以相关性强度、置信区间和FDR校正结果评价重复性。生存分析如事件数允许，使用连续AI分数及预设临床协变量的Cox模型并检验比例风险假设；事件不足时只作描述性探索。当前数据不用于直接预测免疫治疗、化疗或靶向治疗反应，也不据此宣称发现免疫逃逸机制。

![](media/image5.jpeg)技术路线

**（六）计划进度安排。**

<table>
<thead>
<tr class="header">
<th>工作进度</th>
<th>主要工作内容</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td>2025年4月—2025年6月</td>
<td>完成课题前期预试验，总结经验，形成课题设想和标书立项申报工作。</td>
</tr>
<tr class="even">
<td>2025年7月—2026年6月</td>
<td><p>完成数据收集和预处理，建立数据库。</p>
<p>完成患者级标签审计、WSI质控、病理特征提取及弱监督MIL模型开发与内部测试。</p>
<p>探索肿瘤微环境特征</p>
<p>锁定模型与阈值，完成本院独立外部测试、校准/亚组分析及免疫微环境探索性验证。</p></td>
</tr>
<tr class="odd">
<td>2026年7月—2026年12月</td>
<td>数据整理阶段，并完成文章初稿并投递。</td>
</tr>
<tr class="even">
<td>2027年1月—2027年6月</td>
<td>撰写总结报告，项目验收；研究成果推广到临床，发表论文1篇。</td>
</tr>
</tbody>
</table>

**  
（七）现有工作基础和条件。**

一、前期研究基础

1.本课题申请团队已初步完成TCGA数据采集工作，并分析了相关临床特征，见图3

![](media/image6.jpeg)图3：共620组数据，不同样本组中临床特征分布的情况，其中横坐标代表不同的临床信息，纵坐标代表相应分组样本中包含的临床信息的百分比，不同的颜色代表不同的分组。通过卡方检验分析不同组之间的显著性p值，n(obs)代表用于分析的样本数量。

2.本课题组成员已初步开展相关病理切片及图像化采集，见图4：

图![](media/image7.jpeg)4：病理图像特征像素化采集

2\. 课题组成员由临床经验丰富的医师组成；团队人员结构合理，备较强的科研攻关和项目管理能力并已经完成数个相关课题。其中本项目XX组员研究人工智能方向多年，并发表SCI一篇（IF=6.5），另有组员主持县级科研项目《错配修复蛋白(MMR)在结直肠癌中的应用》，发表论文《结直肠癌中MMR蛋白表达意义的验证与研究》。

二、申请单位、合作单位、项目组及成员承担能力及条件

（1）本课题申报单位为浙江省县域医共体改革试点单位，于2017年11月成立医共体集团，由三家县级院区，以及8家卫生院组成。现有在职职工2295人。辖区户籍人口约27万，流动人口约16万。通过整合型医疗卫生服务体系建设，全面落实省委省政府医共体建设“六新”要求。拥有丰富的信息资源、多学科的人才队伍，持续贯彻实施开展基本公共卫生服务技术指导，服务效果监测、绩效管理等相关领域的理论和实践研究，单位具备完善的软硬件设施，走在县域医共体前列，为本课题开展提供可靠的基础条件和组织保障。

（2）本学科是县域内龙头学科，具有充足的患者资源，能够提供足够的临床标本；建立数据库。其他组别人员与项目申请人长期合作，能够完成本项目中涉及到的临床诊疗、操作、及分析步骤。以上都保证本项目顺利进行。

（3）申请人，男，29周岁，本硕连读于医科大学，2022年6月毕业后于我单位工作至今2年，获集团先进个人。曾第一作者发表论文 “Comparison between renal pelvic and ureteral tumors in muscle-invasive upper tract urothelial carcinoma.\[J\] .Cancer Sci, 2023, 114: 984-994.”；

目前参与项目：县城医共体下不同动员模式对重点人群结直肠癌筛查依从性的研究（GTCZ-2023-ZJ-04 ）

二、经费概算

**（一）市级科技计划项目经费概算表**

单位：万元

<table>
<thead>
<tr class="header">
<th><strong>概算科目名称</strong></th>
<th><strong>合计</strong></th>
<th><strong>其中</strong></th>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td></td>
<td></td>
<td><p><strong>市级财政</strong></p>
<p><strong>科技经费</strong></p></td>
<td><p><strong>归口部门</strong></p>
<p><strong>配套经费</strong></p></td>
<td><p><strong>承担单位</strong></p>
<p><strong>自筹经费</strong></p></td>
</tr>
<tr class="even">
<td><strong>一、经费支出（合计）</strong></td>
<td>4.0</td>
<td></td>
<td>2.0</td>
<td>2.0</td>
</tr>
<tr class="odd">
<td>（一）直接费用</td>
<td>3.6</td>
<td></td>
<td>2.0</td>
<td>1.6</td>
</tr>
<tr class="even">
<td>1、设备费</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>（1）购置设备费</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>（2）试制设备费</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>（3）设备租赁费</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>2、业务费</td>
<td>3.0</td>
<td>0</td>
<td>2.0</td>
<td>1.0</td>
</tr>
<tr class="odd">
<td>3、劳务费</td>
<td>0.6</td>
<td></td>
<td></td>
<td>0.6</td>
</tr>
<tr class="even">
<td>（二）间接费用（管理费/激励费）</td>
<td>0.4</td>
<td></td>
<td></td>
<td>0.4</td>
</tr>
<tr class="odd">
<td></td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td><strong>二、经费来源（合计）</strong></td>
<td>4.0</td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>1、申请市财政经费</td>
<td>0</td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>2、归口部门配套拨款</td>
<td>2.0</td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>3、自筹经费</td>
<td>2.0</td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="even">
<td>（1）单位自有货币资金</td>
<td>2.0</td>
<td></td>
<td></td>
<td></td>
</tr>
<tr class="odd">
<td>（2）其他资金（请说明）</td>
<td></td>
<td></td>
<td></td>
<td></td>
</tr>
</tbody>
</table>

**（二）经费概算说明**

> 1、对承担单位和相关部门承诺提供的支撑条件进行说明。

本项目预算总经费4万元，由归口部门配套拨款2万元，自筹经费2万元。

2、对各科目支出的主要用途、与项目研究的相关性、概算方法、概算依据进行分析说明；对其他来源经费进行说明。

下面对各科研项目支出的主要用途、与项目研究的相关性、预赛方法、预赛依据进行分析说明：

（1）业务费

预算经费3.6万元， 归口部门配套经费支出2万，自筹经费支出1.6万。主要用于肿瘤MMR检测、多重免疫荧光检测、出版、文献、会议、差旅、专家咨询费等费用，以及其他相关支出。

（2）激励费：

预算经费0.4万元，均由自筹经费支出。主要用于科研人员奖励的相关支出。
