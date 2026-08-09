from __future__ import annotations

import argparse
import copy
import hashlib
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W14_NS = "http://schemas.microsoft.com/office/word/2010/wordml"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS, "w14": W14_NS}

W = f"{{{W_NS}}}"
W14 = f"{{{W14_NS}}}"
XML = f"{{{XML_NS}}}"

CITATION_RE = re.compile(r"(\[(?:\d+(?:\s*[-–,]\s*\d+)*)\])")


def text_of(element: etree._Element) -> str:
    return "".join(
        element.xpath(".//w:t/text() | .//w:delText/text()", namespaces=NS)
    )


def accept_revisions(root: etree._Element) -> None:
    """Accept ordinary insertion/deletion/move wrappers in document.xml."""
    for tag, keep_when_accepting in (
        ("moveTo", True),
        ("moveFrom", False),
        ("ins", True),
        ("del", False),
    ):
        for element in reversed(root.xpath(f".//w:{tag}", namespaces=NS)):
            parent = element.getparent()
            if parent is None:
                continue
            if keep_when_accepting:
                index = parent.index(element)
                children = list(element)
                parent.remove(element)
                for offset, child in enumerate(children):
                    parent.insert(index + offset, child)
            else:
                parent.remove(element)


def disable_revision_tracking(settings_root: etree._Element | None) -> None:
    if settings_root is None:
        return
    for element in settings_root.xpath(".//w:trackRevisions", namespaces=NS):
        parent = element.getparent()
        if parent is not None:
            parent.remove(element)


def first_run_properties(paragraph: etree._Element) -> etree._Element | None:
    candidates = paragraph.xpath(".//w:r[w:t or w:delText]/w:rPr", namespaces=NS)
    if candidates:
        return copy.deepcopy(candidates[0])
    candidates = paragraph.xpath(".//w:r/w:rPr", namespaces=NS)
    return copy.deepcopy(candidates[0]) if candidates else None


def add_run(
    paragraph: etree._Element,
    text: str,
    run_properties: etree._Element | None,
    *,
    superscript: bool = False,
) -> None:
    if not text:
        return
    run = etree.Element(W + "r")
    if run_properties is not None:
        props = copy.deepcopy(run_properties)
        for vert_align in props.findall(W + "vertAlign"):
            props.remove(vert_align)
        if superscript:
            vert_align = etree.SubElement(props, W + "vertAlign")
            vert_align.set(W + "val", "superscript")
        run.append(props)
    elif superscript:
        props = etree.SubElement(run, W + "rPr")
        vert_align = etree.SubElement(props, W + "vertAlign")
        vert_align.set(W + "val", "superscript")
    text_element = etree.SubElement(run, W + "t")
    if text[:1].isspace() or text[-1:].isspace():
        text_element.set(XML + "space", "preserve")
    text_element.text = text
    paragraph.append(run)


def replace_paragraph(
    paragraph: etree._Element,
    text: str,
    *,
    superscript_citations: bool = True,
) -> None:
    run_properties = first_run_properties(paragraph)
    for child in list(paragraph):
        if child.tag != W + "pPr":
            paragraph.remove(child)
    if not superscript_citations:
        add_run(paragraph, text, run_properties)
        return
    for token in CITATION_RE.split(text):
        if not token:
            continue
        add_run(
            paragraph,
            token,
            run_properties,
            superscript=bool(CITATION_RE.fullmatch(token)),
        )


def deterministic_para_id(seed: str, used_ids: set[str]) -> str:
    counter = 0
    while True:
        digest = hashlib.sha256(f"{seed}:{counter}".encode("utf-8")).hexdigest()
        candidate = digest[:8].upper()
        if candidate not in used_ids and candidate != "00000000":
            used_ids.add(candidate)
            return candidate
        counter += 1


def clone_paragraph(
    template: etree._Element,
    text: str,
    *,
    seed: str,
    used_ids: set[str],
    superscript_citations: bool = True,
) -> etree._Element:
    paragraph = copy.deepcopy(template)
    paragraph.set(W14 + "paraId", deterministic_para_id(seed, used_ids))
    paragraph.set(W14 + "textId", "77777777")
    replace_paragraph(
        paragraph, text, superscript_citations=superscript_citations
    )
    return paragraph


def replace_range(
    body: etree._Element,
    start: etree._Element,
    end: etree._Element,
    specs: list[tuple[str, str]],
    *,
    heading_template: etree._Element,
    body_template: etree._Element,
    used_ids: set[str],
    seed_prefix: str,
) -> None:
    start_index = body.index(start)
    end_index = body.index(end)
    if end_index < start_index:
        raise ValueError("Invalid replacement range")
    templates = {"heading": heading_template, "body": body_template}
    new_elements: list[etree._Element] = []
    for position, (kind, text) in enumerate(specs):
        if kind not in templates:
            raise ValueError(f"Unsupported paragraph kind: {kind}")
        new_elements.append(
            clone_paragraph(
                templates[kind],
                text,
                seed=f"{seed_prefix}:{position}:{text}",
                used_ids=used_ids,
            )
        )
    for element in list(body)[start_index : end_index + 1]:
        body.remove(element)
    for offset, element in enumerate(new_elements):
        body.insert(start_index + offset, element)


def replace_exact_text(
    root: etree._Element, old: str, new: str, *, required: bool = True
) -> int:
    matches = [
        paragraph
        for paragraph in root.xpath(".//w:p", namespaces=NS)
        if text_of(paragraph) == old
    ]
    for paragraph in matches:
        replace_paragraph(paragraph, new)
    if required and not matches:
        raise ValueError(f"Could not find exact paragraph text: {old}")
    return len(matches)


def update_core_modified(core_root: etree._Element | None) -> None:
    if core_root is None:
        return
    dcterms_ns = "http://purl.org/dc/terms/"
    modified = core_root.find(f"{{{dcterms_ns}}}modified")
    if modified is not None:
        modified.text = (
            datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        )


def write_docx(
    source: Path,
    output: Path,
    replacements: dict[str, bytes],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(
        output, "w", zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            payload = replacements.get(info.filename, zin.read(info.filename))
            zout.writestr(info, payload)


def serialize(root: etree._Element) -> bytes:
    return etree.tostring(
        root,
        xml_declaration=True,
        encoding="UTF-8",
        standalone="yes",
    )


def build_document(source: Path, output: Path) -> None:
    with zipfile.ZipFile(source, "r") as archive:
        document_root = etree.fromstring(archive.read("word/document.xml"))
        settings_root = (
            etree.fromstring(archive.read("word/settings.xml"))
            if "word/settings.xml" in archive.namelist()
            else None
        )
        core_root = (
            etree.fromstring(archive.read("docProps/core.xml"))
            if "docProps/core.xml" in archive.namelist()
            else None
        )

    accept_revisions(document_root)
    disable_revision_tracking(settings_root)
    update_core_modified(core_root)

    body = document_root.find(".//w:body", namespaces=NS)
    if body is None:
        raise ValueError("word/document.xml does not contain w:body")
    original = list(body)
    if len(original) != 142:
        raise ValueError(f"Unexpected body child count: {len(original)} (expected 142)")

    used_ids = {
        value
        for value in document_root.xpath("//w:p/@w14:paraId", namespaces=NS)
        if value
    }

    # Background: evidence-based scope and realistic clinical positioning.
    replace_paragraph(
        original[16],
        "近年来，计算病理研究证实，深度学习能够从常规苏木精-伊红（H&E）染色全视野数字病理切片（WSI）中学习与微卫星不稳定性（MSI）相关的形态信号。早期研究在TCGA及独立队列中完成了概念验证，后续多中心研究进一步显示，扩大患者数量、采用弱监督学习并进行跨中心测试可明显提高模型的稳定性[10-17]。但现有证据支持的临床定位主要是高敏感度预筛或分诊，模型结果仍需经MMR免疫组织化学（IHC）、MSI-PCR或经验证的NGS方法确认，不能据此独立决定免疫治疗。",
    )
    replace_paragraph(
        original[17],
        "本项目拟以TCGA-COAD/READ诊断性WSI作为开发队列，以本院连续病例作为一次性、锁定后的独立外部测试队列，构建患者级MSI-H/dMMR预测模型。模型采用病理预训练特征与注意力多实例学习进行切片级及患者级聚合，系统评价判别能力、校准度和跨域泛化能力；在此基础上，使用完全交叉拟合的患者级预测分数探索其与转录组免疫特征及多重免疫荧光结果的关联。该部分定位为探索性生物学验证，不将相关性外推为治疗反应预测或免疫逃逸的因果机制。",
    )

    # Replace the prior AI literature review with primary-study evidence.
    literature_paragraphs = [
        (
            original[31],
            "2019年，Kather等首次证明可从常规H&E WSI直接预测胃肠道肿瘤的MSI状态，并在结直肠癌独立队列中获得患者级AUROC 0.84，说明MSI相关形态信号具有跨队列可重复性[10]。随后Echle等在8836例结直肠癌的国际多队列研究中，以6406例进行开发、771例进行独立外部测试，开发队列AUROC为0.92，颜色标准化后的外部AUROC为0.96；该研究同时表明，在少数类终点中除AUROC外还必须报告AUPRC和固定高敏感度工作点的特异度[11]。",
        ),
        (
            original[32],
            "WSI具有十亿像素量级，而MSI标签通常仅在患者或切片层面获得，因此不能将所有图块简单赋予患者标签后随机划分。多实例学习将一张切片视为由多个图块组成的“包”，通过注意力聚合学习少量高信息区域，能够在不要求逐图块标注的情况下完成切片分类。CLAM等弱监督方法为此提供了成熟框架[12]；近期病理基础模型可通过大规模自监督预训练提供更适合病理图像的冻结特征，在小标注队列中比从零训练大型CNN更可行[18]。",
        ),
        (
            original[33],
            "跨中心域偏移仍是临床转化的核心限制。Yamashita等的模型从内部AUROC 0.93降至外部0.78[13]；Jiang等采用域适配与MIL后，在手术标本外部队列获得约0.85的AUROC，而活检仅约0.77[14]。Guo等的Swin Transformer在跨研究外部测试中获得AUROC 0.90[15]；Wagner等在16个队列、超过13000例患者中使用Transformer聚合，提高了跨中心及切除标本到活检的泛化能力[16]。Saillard等对600例连续病例进行盲法、双扫描仪测试，取得0.96-0.98的敏感度但特异度约0.46，进一步说明该类模型更适合作为预筛工具[17]。",
        ),
        (
            original[34],
            "因此，本项目不再采用图块级随机划分、单一Inception V3端到端训练或目标检测框作为主要方案，而采用“患者级数据治理—统一物理分辨率质控—病理预训练编码器—注意力多实例聚合—锁定外部测试”的技术路线。近期中国多中心研究显示，特征型MIL在充分数据与严格外部验证下可取得较高性能，但仍需独立复现[19]。研究全过程将依据CLAIM 2024和TRIPOD+AI报告数据流、模型选择、性能与不确定性[22,23]。",
        ),
    ]
    for paragraph, new_text in literature_paragraphs:
        replace_paragraph(paragraph, new_text)

    replace_paragraph(
        original[51],
        "针对结直肠癌MSI-H/dMMR筛查仍依赖额外检测的问题，本项目拟开发一个基于常规H&E WSI的患者级弱监督预测模型。首先，从GDC获取TCGA-COAD/READ诊断性WSI并建立可追溯的患者级标签与数据清单；其次，使用病理预训练编码器和注意力多实例学习构建模型，在患者级嵌套交叉测试中完成模型选择、校准和阈值锁定；随后，在不参与任何调参的本院连续病例中进行独立外部测试。主要目标是评价MSI-H/dMMR预筛模型的判别、校准与跨域稳健性，标准IHC/PCR/NGS仍为确认依据。模型的交叉拟合分数与转录组免疫特征、多重免疫荧光之间的关系作为探索性次要目标。",
    )

    research_specs = [
        ("heading", "（1）数据来源、患者级标签与数据冻结"),
        (
            "body",
            "1）通过GDC API检索TCGA-COAD和TCGA-READ项目的开放获取Diagnostic Slide（SVS）文件，保存查询JSON、GDC数据发布版本和日期、file_id、file_name、MD5、case_id、case submitter_id、sample/portion/slide层级元数据及下载manifest。最终分别报告WSI数、唯一患者数、获得合格标签的患者数、QC后患者数及每项排除原因，不以“图片份数”代替样本量。",
        ),
        (
            "body",
            "2）建立独立的患者级标签表。主要终点定义为MSI-H/dMMR（阳性）与MSS/pMMR（阴性）；记录原始检测结果、检测方法、来源版本及冲突处理。主分析排除MSI-L、结果不确定、标签缺失以及“高突变但无MSI检测结果”的病例；将MSI-L并入非MSI-H仅作为预设敏感性分析。本院以四蛋白MMR-IHC或经验证的MSI-PCR/NGS为参考标准，结果冲突时由预先规定的流程复核。",
        ),
        ("heading", "（2）WSI质控与标准化预处理"),
        (
            "body",
            "1）建立患者—标本—组织块—切片—图块五级数据结构。同一患者的全部切片始终进入同一数据分区；通过GDC MD5识别完全重复文件，并以缩略图相似性检查重扫或近重复图像。记录FFPE/冰冻类型、扫描仪、倍率、每像素微米数（MPP）、染色批次及年份。排除无法读取、严重失焦、折叠、墨迹、组织或肿瘤不足的切片，并保留病例流图。",
        ),
        (
            "body",
            "2）在低倍图像上生成组织掩膜，于20×等效分辨率（约0.5 μm/px）提取224×224或256×256像素非重叠图块，过滤低组织占比、明显模糊和伪影图块。每例限制最大图块数并采用患者均衡抽样，避免组织面积较大的患者在训练中获得不成比例的权重。主分析采用组织级弱监督学习，病理医师粗粒度肿瘤ROI作为预设敏感性分析。",
        ),
        (
            "body",
            "3）训练阶段仅在开发数据上实施旋转、翻转及HED/HSV染色增强。Macenko颜色标准化以训练集模板完成，并与“仅染色增强”和“增强+标准化”进行消融比较[20]；不得使用本院外部测试切片选择颜色模板或任何预处理参数。",
        ),
        ("heading", "（3）病理预训练特征与弱监督多实例学习"),
        (
            "body",
            "1）主要方案使用冻结的病理自监督编码器提取图块特征，优先采用许可证允许且版本可追溯的UNI模型[18]；以ImageNet预训练ResNet50特征加均值池化作为基线，并记录模型名称、权重哈希、输入归一化方法及预训练数据是否可能包含TCGA。若存在预训练数据污染风险，将采用不含TCGA的编码器进行敏感性分析。",
        ),
        (
            "body",
            "2）采用门控注意力多实例学习或预先固定版本的CLAM聚合图块特征[12,21]，形成图块→切片→患者的两级概率。多张切片患者的切片概率在患者层面再次聚合。模型输出为患者级MSI-H/dMMR概率及用于质控和假设生成的注意力热图；不输出与任务不匹配的“良恶性预测框”，也不把注意力区域解释为真实病灶边界或因果机制。",
        ),
        (
            "body",
            "3）类别不平衡仅在训练折内处理，采用患者级加权二元交叉熵和患者均衡采样；focal loss仅作为预设敏感性分析。通过内层交叉验证选择学习率、权重衰减、注意力维度、每例图块数和早停轮次，候选模型使用完全相同的患者折与随机种子进行比较，并保留均值池化、ImageNet编码器及颜色处理的消融结果。",
        ),
        ("heading", "（4）患者级内部测试、模型锁定与独立外部测试"),
        (
            "body",
            "1）开发阶段采用按case_id分组、按MSI状态及COAD/READ分层的嵌套五折交叉测试。外层折产生完全out-of-fold患者级预测，内层折用于调参与早停；严禁图块级或切片级随机拆分。另进行按组织来源中心（TSS）留一和扫描条件分层的敏感性分析，审计模型是否学习中心、扫描仪或染色批次等捷径。",
        ),
        (
            "body",
            "2）主要指标为患者级AUROC及95%置信区间；同时报告AUPRC、Brier score、校准截距/斜率、校准曲线，以及敏感度、特异度、PPV、NPV、F1和混淆矩阵。使用患者级分层bootstrap估计置信区间并进行配对模型比较。在内部out-of-fold结果上预设约95%敏感度的预筛工作点，完成温度缩放、模型权重和阈值锁定后，才在本院队列进行一次性盲法外部测试。",
        ),
        (
            "body",
            "3）本院病例不得参与模型、颜色模板、阈值或校准参数选择。外部测试按切除/活检、肿瘤部位、分期、性别、年龄、扫描仪和年份报告亚组结果与置信区间；所有预测失败和缺失病例均纳入病例流图。代码、数据manifest、配置、软件版本、随机种子和模型权重均以哈希冻结，按CLAIM 2024及TRIPOD+AI完整报告[22,23]。",
        ),
        ("heading", "（5）肿瘤免疫微环境的探索性关联分析"),
        (
            "body",
            "1）仅使用TCGA外层交叉测试产生的out-of-fold患者级AI连续分数，与RNA-seq推导的ESTIMATE、MCP-counter、ssGSEA及预设免疫基因签名进行关联分析；调整真实MSI状态、分期、年龄、性别、肿瘤部位及可获得的批次因素，并采用Benjamini-Hochberg方法控制多重比较的假发现率。bulk RNA推断结果不被表述为真实细胞计数或空间分布。",
        ),
        (
            "body",
            "2）在本院预设有限的多重免疫荧光标志物面板、细胞表型和空间终点，病理判读者对AI分数盲法；比较AI连续分数、注意力高低区域与免疫细胞密度/邻近关系。若图像无法可靠配准，则只进行切片或患者层面的相关分析，不声称逐像素空间投射。",
        ),
        (
            "body",
            "3）上述分析用于验证形态学信号与免疫微环境是否存在可重复关联并生成后续实验假设。TCGA缺乏适合本研究的免疫治疗疗效终点，因此本项目不以当前数据直接预测ICI、化疗或靶向治疗获益，也不将相关性解释为免疫逃逸的因果机制。",
        ),
    ]
    replace_range(
        body,
        original[53],
        original[64],
        research_specs,
        heading_template=original[53],
        body_template=original[54],
        used_ids=used_ids,
        seed_prefix="research_content",
    )

    technical_specs = [
        ("heading", "（1）患者级数据治理与弱监督建模："),
        (
            "body",
            "WSI只有患者或切片级MSI标签，技术关键是严格保持患者层级并避免伪重复。研究以case_id为不可拆分分组键，采用病理预训练编码器和门控注意力MIL完成图块、切片和患者三级聚合；冻结编码器可降低小样本过拟合和算力需求，患者均衡采样可防止大切片主导损失。模型输出患者级概率及注意力热图，主要用途限定为研究性预筛。",
        ),
        ("heading", "（2）域偏移控制与锁定外部测试："),
        (
            "body",
            "本院与TCGA在人群、制片、染色和扫描仪方面存在系统差异。研究通过统一物理分辨率、训练期染色增强、颜色标准化消融、中心/扫描仪捷径审计及TSS留一测试评价跨域稳健性。最终模型、校准参数和高敏感度阈值在外部测试前全部冻结，本院连续病例只进行一次性盲法测试；如使用本院标签重新校准或微调，必须作为独立的模型更新分析报告。",
        ),
        ("heading", "（3）交叉拟合分数与免疫微环境的探索性验证："),
        (
            "body",
            "转录组分析仅使用完全out-of-fold的AI连续分数，预设免疫签名和协变量并控制FDR；本院多重免疫荧光采用有限标志物面板和盲法判读。该设计用于评估AI形态学信号在真实MSI状态之外是否仍与免疫浸润相关，避免使用训练内分数造成循环论证，也避免把bulk RNA推断或注意力热图误写为空间真值、治疗反应或因果机制。",
        ),
    ]
    replace_range(
        body,
        original[66],
        original[71],
        technical_specs,
        heading_template=original[66],
        body_template=original[67],
        used_ids=used_ids,
        seed_prefix="technical_key",
    )

    goal_texts = [
        "1）构建可追溯的患者—标本—切片—图块标准化数据库，完成TCGA-COAD/READ WSI、临床及分子标签的数据冻结、质量控制和泄漏审计。",
        "2）建立病理预训练特征与注意力多实例学习相结合的患者级MSI-H/dMMR预筛模型，完成嵌套患者级内部测试、校准、阈值锁定和本院独立外部测试，量化其判别能力、校准度及跨中心稳健性。",
        "3）使用交叉拟合AI连续分数探索其与转录组免疫签名及本院多重免疫荧光终点的关联，为后续机制研究生成可检验假设；不将本阶段结果外推为标准检测替代、治疗反应预测或因果机制证据。",
    ]
    for paragraph, new_text in zip(original[79:82], goal_texts, strict=True):
        replace_paragraph(paragraph, new_text)

    implementation_specs = [
        (
            "body",
            "开发队列来自TCGA-COAD/READ。使用GDC API按项目、Diagnostic Slide、SVS和开放权限检索并冻结manifest，同时下载临床和分子元数据。以GDC case_id作为患者唯一分组键，建立包含原始MSI/MMR结果、检测方法、协调后标签、文件MD5及QC状态的数据字典。最终以患者数而非WSI或图块数作为统计样本量，并绘制检索、标签匹配、质量排除和最终入组的病例流图。本院队列按预设日期范围连续纳入，模型开发人员与参考标准判读人员相互盲法。",
        ),
        ("heading", "（2）WSI质控、图块提取与特征编码"),
        (
            "body",
            "1）检查SVS可读性、金字塔层级、MPP、组织面积、扫描仪及FFPE/冰冻类型，自动筛除低组织占比、失焦、折叠、墨迹和盖玻片边缘，并由两名具有5年以上资历的病理医师对排除及边界病例进行盲法复核。完全重复切片按MD5去重，近重复或重扫切片以缩略图相似性审计。",
        ),
        (
            "body",
            "2）在低倍层生成组织掩膜，并按约0.5 μm/px提取224×224或256×256像素图块；每位患者先均衡抽取切片，再在切片内抽取图块，限制每例最大图块数。训练期实施几何及染色增强，Macenko标准化仅使用训练折模板并作为消融因素[20]。所有切片和图块继承患者分区，禁止图块随机跨折。",
        ),
        (
            "body",
            "3）使用冻结的病理自监督编码器提取图块embedding，主要采用可追溯版本的UNI[18]，并设置ImageNet ResNet50均值池化基线。特征按切片保存，同时记录坐标、组织比例、QC标志、编码器版本和权重哈希，避免每次训练重复读取WSI并保证结果可复现。",
        ),
        ("heading", "（3）模型训练、内部测试、校准与锁定"),
        (
            "body",
            "1）采用门控注意力MIL/CLAM将图块特征聚合为切片概率，再聚合为患者概率[12,21]。训练损失为患者级加权二元交叉熵，使用患者均衡采样。以case_id分组、MSI状态及COAD/READ分层实施嵌套五折交叉测试；内层选择超参数和早停轮次，外层仅生成out-of-fold评价结果。",
        ),
        (
            "body",
            "2）比较均值池化、ImageNet编码器、病理编码器、颜色标准化及有/无病理ROI等预设模型和消融项。所有候选模型使用相同折、相同随机种子及患者级配对bootstrap进行比较；不根据本院数据选择模型。另以TSS、扫描倍率和FFPE/冰冻类型进行留一或分层敏感性分析，并训练中心/扫描仪判别器审计非生物学捷径。",
        ),
        (
            "body",
            "3）基于内部out-of-fold预测拟合温度缩放参数并预设约95%敏感度的预筛阈值。确定主要模型后冻结代码版本、依赖环境、manifest、预处理参数、模型权重、校准参数和阈值；仅在冻结完成后启动本院一次性独立外部测试。",
        ),
        ("heading", "（4）本院独立外部测试与结果可视化"),
        (
            "body",
            "1）本院以四蛋白MMR-IHC或经验证的MSI-PCR/NGS为参考标准，IHC与分子结果冲突时按预设规则复核。主要报告患者级AUROC及95%CI，并报告AUPRC、Brier score、校准截距/斜率、敏感度、特异度、PPV、NPV、F1和混淆矩阵；按切除/活检、部位、分期、年龄、性别、扫描仪和年份进行带置信区间的亚组分析。",
        ),
        (
            "body",
            "2）结果以患者级风险概率、校准图、ROC/PR曲线及注意力热图呈现。病理医师盲法审阅高/低注意力图块中的肿瘤浸润淋巴细胞、黏液、低分化及坏死等形态，分析错误和伪影来源。注意力图仅用于质控与可解释性探索，不作为病变框、空间细胞真值或因果证据。",
        ),
        ("heading", "（5）肿瘤免疫微环境的探索性分析"),
        (
            "body",
            "1）在TCGA中仅使用外层交叉测试的患者级out-of-fold连续分数，与ESTIMATE、MCP-counter、ssGSEA及预设免疫基因签名关联；调整真实MSI状态和临床协变量，使用Benjamini-Hochberg方法控制FDR。检验AI分数在真实MSI状态之外是否仍提供免疫微环境信息，避免仅重复已知的MSI-TME关联。",
        ),
        (
            "body",
            "2）本院多重免疫荧光预设标志物、细胞表型、肿瘤区/间质区及邻近关系等有限终点，盲法比较AI连续分数和免疫细胞密度或空间指标。只有在可靠配准条件下才进行区域级比较，否则限定为切片或患者级相关分析。",
        ),
        (
            "body",
            "3）以相关性强度、置信区间和FDR校正结果评价重复性。生存分析如事件数允许，使用连续AI分数及预设临床协变量的Cox模型并检验比例风险假设；事件不足时只作描述性探索。当前数据不用于直接预测免疫治疗、化疗或靶向治疗反应，也不据此宣称发现免疫逃逸机制。",
        ),
    ]
    replace_range(
        body,
        original[89],
        original[101],
        implementation_specs,
        heading_template=original[90],
        body_template=original[89],
        used_ids=used_ids,
        seed_prefix="implementation",
    )

    replace_exact_text(
        document_root,
        "提取深度学习特征并构建模型。",
        "完成患者级标签审计、WSI质控、病理特征提取及弱监督MIL模型开发与内部测试。",
    )
    replace_exact_text(
        document_root,
        "通过临床验证深度学习评估策略有效性",
        "锁定模型与阈值，完成本院独立外部测试、校准/亚组分析及免疫微环境探索性验证。",
    )

    # Correct malformed imported references [2] and [3].
    replace_paragraph(
        original[38],
        "[2] Liu XY, Kang B, Cheng YX, et al. The short-term and oncologic outcomes of younger VS older colorectal cancer patients undergoing primary surgery: a propensity score matching analysis[J]. BMC Cancer, 2022, 22(1): 153. doi:10.1186/s12885-022-09246-4.",
        superscript_citations=False,
    )
    replace_paragraph(
        original[39],
        "[3] Sung H, Ferlay J, Siegel RL, et al. Global Cancer Statistics 2020: GLOBOCAN Estimates of Incidence and Mortality Worldwide for 36 Cancers in 185 Countries[J]. CA Cancer J Clin, 2021, 71(3): 209-249. doi:10.3322/caac.21660.",
        superscript_citations=False,
    )

    references = [
        "[10] Kather JN, Pearson AT, Halama N, et al. Deep learning can predict microsatellite instability directly from histology in gastrointestinal cancer[J]. Nat Med, 2019, 25: 1054-1056. doi:10.1038/s41591-019-0462-y.",
        "[11] Echle A, Grabsch HI, Quirke P, et al. Clinical-Grade Detection of Microsatellite Instability in Colorectal Tumors by Deep Learning[J]. Gastroenterology, 2020, 159(4): 1406-1416.e11. doi:10.1053/j.gastro.2020.06.021.",
        "[12] Lu MY, Williamson DFK, Chen TY, et al. Data-efficient and weakly supervised computational pathology on whole-slide images[J]. Nat Biomed Eng, 2021, 5: 555-570. doi:10.1038/s41551-020-00682-w.",
        "[13] Yamashita R, Long J, Longacre T, et al. Deep learning model for the prediction of microsatellite instability in colorectal cancer: a diagnostic study[J]. Lancet Oncol, 2021, 22(1): 132-141. doi:10.1016/S1470-2045(20)30535-0.",
        "[14] Jiang W, Mei WJ, Xu SY, et al. Clinical actionability of triaging DNA mismatch repair deficient colorectal cancer from biopsy samples using deep learning[J]. EBioMedicine, 2022, 81: 104120. doi:10.1016/j.ebiom.2022.104120.",
        "[15] Guo B, Li X, Yang M, et al. Predicting microsatellite instability and key biomarkers in colorectal cancer from H&E-stained images: achieving state-of-the-art predictive performance with fewer data using Swin Transformer[J]. J Pathol Clin Res, 2023, 9(3): 223-235. doi:10.1002/cjp2.312.",
        "[16] Wagner SJ, Reisenbüchler D, West NP, et al. Transformer-based biomarker prediction from colorectal cancer histology: A large-scale multicentric study[J]. Cancer Cell, 2023, 41(9): 1650-1661.e4. doi:10.1016/j.ccell.2023.08.002.",
        "[17] Saillard C, Dubois R, Tchita O, et al. Validation of MSIntuit as an AI-based pre-screening tool for MSI detection from colorectal cancer histology slides[J]. Nat Commun, 2023, 14: 6695. doi:10.1038/s41467-023-42453-6.",
        "[18] Chen RJ, Ding T, Lu MY, et al. Towards a general-purpose foundation model for computational pathology[J]. Nat Med, 2024, 30: 850-862. doi:10.1038/s41591-024-02857-3.",
        "[19] Feng X, Yin W, Ye Q, et al. Deepath-MSI: a clinic-ready deep learning model for microsatellite instability detection in colorectal cancer using whole-slide imaging[J]. npj Precis Oncol, 2025, 9: 302. doi:10.1038/s41698-025-01094-2.",
        "[20] Macenko M, Niethammer M, Marron JS, et al. A method for normalizing histology slides for quantitative analysis[C]//2009 IEEE International Symposium on Biomedical Imaging. 2009: 1107-1110. doi:10.1109/ISBI.2009.5193250.",
        "[21] Ilse M, Tomczak JM, Welling M. Attention-based Deep Multiple Instance Learning[C]//Proceedings of the 35th International Conference on Machine Learning. PMLR, 2018, 80: 2127-2136.",
        "[22] Tejani AS, Klontzas ME, Gatti AA, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update[J]. Radiol Artif Intell, 2024, 6(4): e240300. doi:10.1148/ryai.240300.",
        "[23] Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods[J]. BMJ, 2024, 385: e078378. doi:10.1136/bmj-2023-078378.",
    ]
    # Replace the untraceable prior [10], then append verified primary methods papers.
    reference_template = original[46]
    replace_paragraph(
        original[46], references[0], superscript_citations=False
    )
    reference_parent = original[46].getparent()
    if reference_parent is None:
        raise ValueError("Reference paragraph has no parent")
    insert_index = reference_parent.index(original[46]) + 1
    for offset, reference in enumerate(references[1:]):
        paragraph = clone_paragraph(
            reference_template,
            reference,
            seed=f"reference:{reference}",
            used_ids=used_ids,
            superscript_citations=False,
        )
        reference_parent.insert(insert_index + offset, paragraph)

    # Structural postconditions.
    revision_count = sum(
        len(document_root.xpath(f".//w:{tag}", namespaces=NS))
        for tag in ("ins", "del", "moveTo", "moveFrom")
    )
    if revision_count:
        raise ValueError(f"Tracked revisions remain after edit: {revision_count}")
    full_text = "\n".join(
        text_of(paragraph)
        for paragraph in document_root.xpath(".//w:p", namespaces=NS)
    )
    forbidden = (
        "Labellmg",
        "从全切片病理信息投射出",
        "通过预测框给出的良恶性置信度",
        "随机分为训练组和验证组",
    )
    leftovers = [phrase for phrase in forbidden if phrase in full_text]
    if leftovers:
        raise ValueError(f"Obsolete ML text remains: {leftovers}")
    required_phrases = (
        "注意力多实例学习",
        "患者级AUROC",
        "独立外部测试",
        "TRIPOD+AI",
        "不将相关性解释为免疫逃逸的因果机制",
    )
    missing = [phrase for phrase in required_phrases if phrase not in full_text]
    if missing:
        raise ValueError(f"Required ML content missing: {missing}")

    replacements = {"word/document.xml": serialize(document_root)}
    if settings_root is not None:
        replacements["word/settings.xml"] = serialize(settings_root)
    if core_root is not None:
        replacements["docProps/core.xml"] = serialize(core_root)
    write_docx(source, output, replacements)

    with zipfile.ZipFile(output, "r") as check:
        etree.fromstring(check.read("word/document.xml"))
        if check.testzip() is not None:
            raise ValueError("Output DOCX failed ZIP integrity check")

    print(f"[OK] wrote {output}")
    print(f"[SHA256] {hashlib.sha256(output.read_bytes()).hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_document(args.source, args.output)


if __name__ == "__main__":
    main()
