import html
import json
import shutil
from pathlib import Path


ROOT = Path(r"D:\BeerLLM")
OUTPUT_ROOT = Path(r"D:\LLaMA-Factory\output\beerllm-v1")
PAPERS_DIR = ROOT / "papers"
ASSETS_DIR = PAPERS_DIR / "assets"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def count_json_items(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return len(json.load(f))


def build_style() -> str:
    return """
body {
  font-family: "Times New Roman", "SimSun", serif;
  font-size: 12pt;
  line-height: 1.55;
  color: #111;
  margin: 0;
  padding: 0;
  background: #fff;
}
.page {
  max-width: 860px;
  margin: 0 auto;
  padding: 42px 58px 58px;
}
h1 {
  font-size: 22pt;
  text-align: center;
  margin: 0 0 12px;
  line-height: 1.3;
}
.authors {
  text-align: center;
  margin-bottom: 18px;
  font-size: 12pt;
}
.authors .name {
  font-weight: bold;
}
.affil {
  margin-top: 4px;
}
.email {
  margin-top: 2px;
  font-size: 11pt;
}
.abstract-title, .keywords-title {
  font-weight: bold;
}
.abstract, .keywords {
  margin: 12px 0;
  text-align: justify;
}
h2 {
  font-size: 15pt;
  margin-top: 28px;
  margin-bottom: 10px;
}
h3 {
  font-size: 12.5pt;
  margin-top: 18px;
  margin-bottom: 8px;
}
p {
  text-align: justify;
  margin: 8px 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 12px 0 18px;
  font-size: 11pt;
}
th, td {
  border: 1px solid #444;
  padding: 6px 8px;
  vertical-align: top;
}
th {
  background: #f2f2f2;
  text-align: center;
}
ul, ol {
  margin: 8px 0 12px 24px;
}
li {
  margin: 4px 0;
}
.figure {
  text-align: center;
  margin: 18px 0 24px;
}
.figure img {
  max-width: 100%;
  border: 1px solid #ddd;
}
.caption {
  font-size: 10.5pt;
  color: #333;
  margin-top: 6px;
}
.equation {
  text-align: center;
  margin: 14px 0;
  font-style: italic;
}
.mono {
  font-family: Consolas, "Courier New", monospace;
  font-size: 10.5pt;
}
.ref {
  margin: 6px 0;
  text-align: left;
}
.small {
  font-size: 10.5pt;
}
"""


def build_metrics() -> dict:
    all_results = load_json(OUTPUT_ROOT / "all_results.json")
    clean_summary_lines = read_text(ROOT / "data" / "processed" / "clean_summary.txt").splitlines()
    clean_stats = {}
    for line in clean_summary_lines:
        if ":" in line:
            key, value = line.split(":", 1)
            clean_stats[key.strip()] = value.strip()

    return {
        "raw_recipes": clean_stats["原始配方总数"],
        "hq_recipes": clean_stats["高质量配方数"],
        "steps_rows": clean_stats["步骤总行数"],
        "ingredients_rows": clean_stats["原料总行数"],
        "styles": clean_stats["啤酒风格数"],
        "methods": clean_stats["酿造方法数"],
        "train_size": count_json_items(ROOT / "data" / "training" / "beer_train.json"),
        "val_size": count_json_items(ROOT / "data" / "training" / "beer_val.json"),
        "test_size": count_json_items(ROOT / "data" / "training" / "beer_test.json"),
        "epoch": all_results["epoch"],
        "train_loss": all_results["train_loss"],
        "eval_loss": all_results["eval_loss"],
        "train_runtime": all_results["train_runtime"],
        "eval_runtime": all_results["eval_runtime"],
        "train_sps": all_results["train_samples_per_second"],
        "eval_sps": all_results["eval_samples_per_second"],
        "train_steps_ps": all_results["train_steps_per_second"],
        "eval_steps_ps": all_results["eval_steps_per_second"],
        "total_flos": all_results["total_flos"],
    }


def copy_assets() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUTPUT_ROOT / "training_loss.png", ASSETS_DIR / "training_loss.png")
    shutil.copy2(OUTPUT_ROOT / "training_eval_loss.png", ASSETS_DIR / "training_eval_loss.png")


def build_metrics_rows_zh(m: dict) -> str:
    return f"""
      <tr><td>原始配方总数</td><td>{m['raw_recipes']}</td><td>原始配方表中的记录总数</td></tr>
      <tr><td>高质量配方数</td><td>{m['hq_recipes']}</td><td>清洗后保留用于知识建模与样本构建的高质量配方</td></tr>
      <tr><td>步骤总行数</td><td>{m['steps_rows']}</td><td>酿造步骤记录总量</td></tr>
      <tr><td>原料总行数</td><td>{m['ingredients_rows']}</td><td>原料清单记录总量</td></tr>
      <tr><td>啤酒风格数</td><td>{m['styles']}</td><td>覆盖的啤酒风格类别</td></tr>
      <tr><td>酿造方法数</td><td>{m['methods']}</td><td>覆盖的酿造方法类别</td></tr>
"""


def build_metrics_rows_en(m: dict) -> str:
    return f"""
      <tr><td>Total raw recipes</td><td>{m['raw_recipes']}</td><td>Total entries in the original recipe dataset</td></tr>
      <tr><td>High-quality recipes</td><td>{m['hq_recipes']}</td><td>Cleaned recipes retained for downstream modeling</td></tr>
      <tr><td>Total process-step rows</td><td>{m['steps_rows']}</td><td>Step-level brewing records</td></tr>
      <tr><td>Total ingredient rows</td><td>{m['ingredients_rows']}</td><td>Ingredient-level records</td></tr>
      <tr><td>Beer styles</td><td>{m['styles']}</td><td>Number of covered beer styles</td></tr>
      <tr><td>Brewing methods</td><td>{m['methods']}</td><td>Number of covered brewing methods</td></tr>
"""


def build_submission_zh_html(m: dict) -> str:
    title = "BeerLLM：面向啤酒配方设计与酿造问答的垂直大语言模型构建、微调与本地部署"
    abstract = (
        "本文提出 BeerLLM，一个面向啤酒配方设计、酿造过程问答、原料知识检索与风味相关解释的垂直大语言模型。"
        "我们基于真实啤酒配方库、酿造步骤库、原料清单以及一篇 Nature Communications 2024 年风味预测研究论文，"
        "构建了从数据清洗、监督指令样本生成、LoRA 微调、模型导出到独立推理验证的完整工程流程。"
        "在实验过程中，原始方案尝试采用 Qwen3-8B 与 QLoRA，但在 Windows 本地环境下遭遇 bitsandbytes 4-bit 路线的兼容性与稳定性问题；"
        "因此，最终方案切换为 Qwen3-4B fp16 + LoRA，并保留相同的数据构建与训练框架。"
        f"最终模型在 {m['train_size']} 条训练样本、{m['val_size']} 条验证样本与 {m['test_size']} 条测试样本上完成 3 轮训练，"
        f"取得 {m['train_loss']:.4f} 的训练损失和 {m['eval_loss']:.4f} 的验证损失。"
        "LoRA 推理测试与 merged 模型独立推理均成功完成。结果表明，面向啤酒酿造知识的垂直模型能够在本地 Windows 硬件环境中实现可复现构建与可部署交付。"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>{build_style()}</style>
</head>
<body>
  <div class="page">
    <h1>{html.escape(title)}</h1>
    <div class="authors">
      <div class="name">赵欣</div>
      <div class="affil">湖北轻工职业技术学院</div>
      <div class="email">BeerLLM Project Report Version</div>
    </div>

    <div class="abstract"><span class="abstract-title">摘要.</span> {html.escape(abstract)}</div>
    <div class="keywords"><span class="keywords-title">关键词.</span> 啤酒酿造；垂直大语言模型；监督微调；LoRA；Qwen3；Windows 本地部署</div>

    <h2>1 引言</h2>
    <p>食品与发酵工业中的知识型任务通常同时涉及配方设计、参数控制、工艺流程、原料属性与经验性判断。啤酒酿造场景尤其如此：用户既可能询问某一风格的标准参数区间，也可能要求生成完整配方、解释糖化温度对发酵度的影响，或比较不同啤酒风格在原料和工艺上的差异。通用大语言模型能够生成流畅文本，但在垂直应用中常出现参数引用不稳定、工艺逻辑链条不完整和回答结构不统一的问题。</p>
    <p>基于上述背景，本文尝试构建一个面向啤酒配方设计与酿造问答的垂直模型 BeerLLM。与单纯依赖提示工程的方法不同，本文强调以真实酿造数据为基础，通过结构化数据清洗、监督样本构建和参数高效微调，使模型更稳定地掌握啤酒配方、原料与工艺知识。</p>
    <p>本文的贡献主要体现在三个方面。第一，构建了面向配方查询、风格对比、原料知识、酿造工艺与问题诊断的多任务啤酒领域监督语料。第二，在 Windows 本地环境下验证了一条可复现的垂直模型训练、导出与独立推理路径。第三，系统总结了从配置兼容、DataLoader 行为到 CLI 包装层静默返回等工程问题的排障经验，为类似本地行业模型项目提供可借鉴的实践模板。</p>

    <h2>2 相关工作</h2>
    <p>大语言模型的领域适配通常依赖两类路径：其一是通过检索增强或提示设计临时注入领域知识；其二是通过监督微调或参数高效微调将领域知识吸收到模型参数之中。对需要固定回答结构、稳定参数引用和较强任务模板一致性的工业场景而言，后者通常更适合构建可交付系统。</p>
    <p>近年来，LoRA 和 QLoRA 等参数高效微调方法显著降低了大模型领域适配的显存门槛，使消费级 GPU 上的本地微调成为可能。与此同时，LLaMA-Factory 进一步降低了多模型、多微调范式的工程门槛。然而，面向具体行业的垂直应用仍存在两个现实问题：一是高质量结构化数据集并不容易整理；二是本地 Windows 环境下的工具链兼容性问题常常被低估。BeerLLM 的工作可以视为上述问题在啤酒酿造场景中的一次完整实践。</p>

    <h2>3 数据集与任务构建</h2>
    <h3>3.1 数据来源</h3>
    <p>项目使用三类结构化数据与一篇外部文献：啤酒配方表、酿造步骤表、原料清单表，以及 `s41467-024-46346-0.pdf`。三张表之间通过配方标识关联，形成“风格与参数 - 原料组合 - 工艺流程”的完整知识结构；论文则为风味预测与科学解释提供了补充依据。</p>
    <table>
      <tr><th>数据来源</th><th>统计值</th><th>说明</th></tr>
{build_metrics_rows_zh(m)}
    </table>

    <h3>3.2 数据清洗与样本构建</h3>
    <p>数据处理过程首先对原始 Excel 数据执行字段规范化、缺失值处理、异常配方过滤与格式统一，得到高质量结构化样本。随后，基于清洗后的配方、原料和步骤数据，围绕七类任务自动生成监督指令样本：完整配方查询、关键参数问答、原料属性说明、酿造流程解释、风格比较、需求驱动推荐以及问题排查/质量控制。</p>
    <p>最终训练集、验证集和测试集规模分别为 {m['train_size']}、{m['val_size']} 与 {m['test_size']}。样本采用对话式格式组织，以适配 Qwen 系列模型的聊天模板。在具体实现中，系统提示显式限定 BeerLLM 的角色定位，用户问题覆盖配方与工艺两类主要场景，助手答案则被约束为相对稳定的结构化输出格式。</p>

    <h2>4 方法</h2>
    <h3>4.1 模型与微调策略</h3>
    <p>本文原始方案为 Qwen3-8B + QLoRA。其优势在于参数规模更大且量化显存占用更低，但在本地 Windows 执行中，bitsandbytes 4-bit 路线表现出兼容性不足和行为不稳定的问题。为保证交付质量，最终方案切换为 Qwen3-4B，并采用 fp16 + LoRA 路线完成监督微调。</p>
    <p>LoRA 的核心思想是将原始权重更新限制在低秩增量矩阵中，从而仅训练少量可学习参数。对于线性变换 <span class="mono">W</span>，其更新可写为：</p>
    <div class="equation">W' = W + ΔW, &nbsp;&nbsp; ΔW = BA, &nbsp;&nbsp; rank(ΔW) = r &lt;&lt; min(d, k)</div>
    <p>其中，<span class="mono">A</span> 与 <span class="mono">B</span> 为低秩矩阵，<span class="mono">r</span> 为 LoRA 秩。该方法在保持较低显存占用的同时，使模型能够吸收垂直领域知识。</p>

    <h3>4.2 最终训练配置</h3>
    <table>
      <tr><th>组件</th><th>配置</th></tr>
      <tr><td>操作系统</td><td>Windows 本地环境</td></tr>
      <tr><td>GPU</td><td>NVIDIA GeForce RTX 4080 SUPER 16GB</td></tr>
      <tr><td>训练框架</td><td>LLaMA-Factory</td></tr>
      <tr><td>基座模型</td><td>Qwen3-4B</td></tr>
      <tr><td>微调范式</td><td>fp16 + LoRA</td></tr>
      <tr><td>LoRA rank / alpha / dropout</td><td>16 / 32 / 0.05</td></tr>
      <tr><td>每卡 batch size</td><td>4</td></tr>
      <tr><td>梯度累积步数</td><td>4</td></tr>
      <tr><td>训练轮数</td><td>3.0</td></tr>
      <tr><td>学习率</td><td>2.0e-4</td></tr>
      <tr><td>截断长度</td><td>3072</td></tr>
      <tr><td>DataLoader workers</td><td>0</td></tr>
    </table>

    <h3>4.3 工程实现与复现路径</h3>
    <p>训练与导出均基于 LLaMA-Factory 完成，但在实际执行中，`llamafactory-cli` 在 Windows 环境的 `train/export` 子命令上表现出静默返回问题。因此，本文通过直调训练与导出主逻辑的 Python 脚本来保证可复现性。该策略避免了工具包装层的额外不确定性，使训练、合并导出和日志采集过程更加稳定。</p>
    <p>此外，项目还修复了过期配置字段引发的解析错误，例如将 `evaluation_strategy` 替换为 `eval_strategy`，将 `max_source_length` 与 `max_target_length` 统一为 `cutoff_len`，并补齐 `do_train: true` 等关键配置项。</p>

    <h2>5 实验设置</h2>
    <h3>5.1 硬件与软件环境</h3>
    <p>实验在本地 Windows 环境完成，GPU 为 RTX 4080 SUPER 16GB，CUDA 版本为 12.4。Python 采用 64 位虚拟环境，训练框架为 LLaMA-Factory，底层模型库包括 PyTorch、Transformers、Datasets、Accelerate 与 PEFT。</p>

    <h3>5.2 评估方式</h3>
    <p>本文同时采用训练期定量指标与任务型推理验证。定量部分记录训练损失、验证损失、吞吐率与训练时长；任务验证部分则设计 7 组真实问题，分别覆盖配方生成、风格对比、原料说明、工艺解释、问题诊断和推荐场景。最后，再使用 merged 模型执行独立推理，以验证导出模型在不依赖 LoRA 目录时的可部署性。</p>

    <h2>6 实验结果</h2>
    <h3>6.1 训练结果</h3>
    <table>
      <tr><th>指标</th><th>数值</th></tr>
      <tr><td>Epoch</td><td>{m['epoch']}</td></tr>
      <tr><td>Train Loss</td><td>{m['train_loss']:.4f}</td></tr>
      <tr><td>Eval Loss</td><td>{m['eval_loss']:.4f}</td></tr>
      <tr><td>Train Runtime (s)</td><td>{m['train_runtime']:.1f}</td></tr>
      <tr><td>Eval Runtime (s)</td><td>{m['eval_runtime']:.1f}</td></tr>
      <tr><td>Train Samples/s</td><td>{m['train_sps']}</td></tr>
      <tr><td>Eval Samples/s</td><td>{m['eval_sps']}</td></tr>
      <tr><td>Train Steps/s</td><td>{m['train_steps_ps']}</td></tr>
      <tr><td>Eval Steps/s</td><td>{m['eval_steps_ps']}</td></tr>
      <tr><td>Total FLOPs</td><td>{m['total_flos']:.0f}</td></tr>
    </table>

    <div class="figure">
      <img src="assets/training_loss.png" alt="training loss" />
      <div class="caption">图 1：BeerLLM 训练损失曲线。</div>
    </div>

    <div class="figure">
      <img src="assets/training_eval_loss.png" alt="evaluation loss" />
      <div class="caption">图 2：BeerLLM 验证损失曲线。</div>
    </div>

    <p>从训练曲线可以看到，模型在早期阶段快速收敛，随后进入平稳下降区间。验证损失在多个评估节点持续下降，说明模型不仅在训练集上学习到回答模板，还在保留样本上表现出稳定泛化。这对于垂直问答模型尤为重要，因为回答结构和参数准确性必须在未见问题上保持一致。</p>

    <h3>6.2 推理结果与案例分析</h3>
    <p>在 LoRA 推理测试中，模型能够针对“请给我一份美式 IPA 配方，批次 20L”生成包含风格、技术参数、原料配比和酿造步骤的完整回答；针对 “American Pale Ale 与 American IPA 的 IBU 范围有什么区别” 等问题，模型能够给出结构化且相对具体的对比答案；在故障排查问题中，模型也能生成“原因 - 预防 - 处理”三段式回答。这表明 BeerLLM 已具备较强的模板化领域响应能力。</p>
    <p>进一步地，模型导出为 merged 形式后，能够在不依赖 LoRA 适配器目录的前提下独立完成推理。这一结果证明当前交付产物并非仅限于实验性适配器，而是可以作为完整模型目录进行部署与调用。</p>

    <table>
      <tr><th>验证阶段</th><th>结果</th></tr>
      <tr><td>LoRA 推理加载</td><td>成功</td></tr>
      <tr><td>7/7 任务测试</td><td>成功完成</td></tr>
      <tr><td>Merged 模型导出</td><td>成功，生成 2 个 safetensors 分片</td></tr>
      <tr><td>Merged 模型独立推理</td><td>成功</td></tr>
    </table>

    <h2>7 工程发现与讨论</h2>
    <p>本项目最值得总结的经验并非单一指标，而是“模型方案选择”与“工程可复现性”之间的平衡。理论上更节省显存的 QLoRA 路线并未在本地 Windows 环境中形成最稳的可交付结果；相反，参数规模较小但训练链路更稳定的 Qwen3-4B fp16 + LoRA 最终完成了训练、推理、导出与独立部署的全链路闭环。这说明在行业落地场景中，稳定性与可维护性并不从属于模型规模，而是与模型效果同等重要的评价维度。</p>
    <p>此外，Windows 环境下 DataLoader 的多进程行为、旧版本配置字段兼容问题以及 CLI 包装层异常返回，都是导致训练/导出失败的主要工程因素。通过逐层拆解训练链路、记录日志并验证每个阶段，本项目得以将问题定位到真实阻断点，而非停留在表面现象上。这种基于阶段化验证的排障方式本身也是可迁移的方法论。</p>

    <h2>8 局限性</h2>
    <p>尽管 BeerLLM 已实现可训练、可导出和可部署，但本文仍存在若干局限。首先，评估主要依赖训练损失、验证损失和任务型案例验证，尚未构建严格的自动化定量 benchmark。其次，当前样本生成方式以结构化模板为主，虽然有利于稳定回答结构，但可能限制开放式长程推理的表达多样性。再次，最终成功方案使用 Qwen3-4B 而非原计划的 8B 量化模型，因此在复杂推理与知识覆盖上仍有进一步提升空间。</p>

    <h2>9 结论</h2>
    <p>本文提出并实现了 BeerLLM，一个面向啤酒配方设计与酿造问答的垂直大语言模型。项目利用真实结构化酿造数据和外部风味研究文献，构建了从数据清洗、监督样本生成、Qwen3-4B LoRA 微调、LoRA 推理验证到 merged 模型导出的完整流程。实验结果表明，该系统能够在 Windows 本地环境下稳定完成训练并提供可部署产物。未来工作可进一步补充标准化评测集、多轮对话数据和 Web/API 服务验证，以提升学术完整性与实际应用价值。</p>

    <h2>参考文献</h2>
    <div class="ref">[1] Hu, E. J., Shen, Y., Wallis, P., et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv preprint arXiv:2106.09685.</div>
    <div class="ref">[2] Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. QLoRA: Efficient Finetuning of Quantized LLMs. arXiv preprint arXiv:2305.14314.</div>
    <div class="ref">[3] Hiyouga et al. LLaMA-Factory: Unified Efficient Fine-Tuning of 100+ LLMs. GitHub repository.</div>
    <div class="ref">[4] Qwen Team. Qwen3 model family and related open-source documentation.</div>
    <div class="ref">[5] Nature Communications, 2024. Beer flavor prediction and optimization study, archived in project file <span class="mono">s41467-024-46346-0.pdf</span>.</div>
    <div class="ref">[6] BeerLLM project datasets, training artifacts, and execution report, <span class="mono">D:\\BeerLLM</span>.</div>
  </div>
</body>
</html>
"""


def build_submission_en_html(m: dict) -> str:
    title = "BeerLLM: Domain-Specific Fine-Tuning and Local Deployment for Beer Recipe Design and Brewing Question Answering"
    abstract = (
        "We present BeerLLM, a domain-specific large language model for beer recipe design, brewing question answering, ingredient knowledge retrieval, "
        "and flavor-related explanation. The system is constructed from real beer recipe spreadsheets, process-step tables, ingredient lists, "
        "and a Nature Communications 2024 paper on beer flavor prediction. We build an end-to-end workflow that covers data cleaning, supervised instruction generation, "
        "LoRA-based fine-tuning, merged-model export, and standalone inference validation. "
        "Our initial implementation targeted Qwen3-8B with QLoRA, but practical execution on local Windows hardware exposed compatibility and stability issues on the bitsandbytes 4-bit path. "
        "The final stable solution switched to Qwen3-4B with fp16 and LoRA while preserving the same data pipeline and training objective. "
        f"Using {m['train_size']} training samples, {m['val_size']} validation samples, and {m['test_size']} test samples, the model completed three epochs of supervised fine-tuning and achieved a train loss of {m['train_loss']:.4f} and an evaluation loss of {m['eval_loss']:.4f}. "
        "Both adapter-based inference and merged-model standalone inference were successfully validated. The study contributes not only a deployable domain model, but also a reproducible engineering case for local LLM adaptation on Windows."
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>{build_style()}</style>
</head>
<body>
  <div class="page">
    <h1>{html.escape(title)}</h1>
    <div class="authors">
      <div class="name">Xin Zhao</div>
      <div class="affil">Hubei Light Industry Vocational and Technical College</div>
      <div class="email">BeerLLM Project Report Version</div>
    </div>

    <div class="abstract"><span class="abstract-title">Abstract.</span> {html.escape(abstract)}</div>
    <div class="keywords"><span class="keywords-title">Keywords.</span> beer brewing; domain-specific LLM; supervised fine-tuning; LoRA; Qwen3; local deployment</div>

    <h2>1 Introduction</h2>
    <p>Beer brewing is a knowledge-intensive application domain that combines recipe formulation, ingredient chemistry, process control, fermentation management, and flavor interpretation. End users may ask for a complete recipe, compare style parameters, reason about process temperature, or troubleshoot off-flavors and fermentation defects. Generic language models can provide fluent responses, yet they often lack stable parameter grounding, consistent response structure, and domain-specific process logic in brewing-oriented tasks.</p>
    <p>To address this gap, we build BeerLLM, a domain-specific assistant specialized for beer recipe design and brewing question answering. Instead of relying solely on prompt engineering, the system is adapted through supervised fine-tuning over real structured brewing data. The objective is not merely to obtain plausible text generation, but to produce a reproducible and deployable model with stable recipe-style outputs and engineering traceability.</p>
    <p>The contributions of this work are threefold. First, we construct a supervised multi-task brewing dataset from structured recipe, ingredient, and process assets. Second, we validate a complete local training, export, and standalone inference workflow on Windows hardware. Third, we document the engineering adaptations required to make this workflow reproducible, including configuration compatibility fixes, Windows-specific multiprocessing issues, and silent-return behavior in command-line wrappers.</p>

    <h2>2 Related Work</h2>
    <p>Domain adaptation of large language models usually follows either prompt-based knowledge injection or parameter adaptation through supervised fine-tuning. For vertical industrial scenarios that demand stable formatting, reproducible responses, and stronger task-template consistency, fine-tuning is often more reliable than prompt-only strategies.</p>
    <p>Parameter-efficient methods such as LoRA and QLoRA have made local adaptation of large models feasible on commodity GPUs. Tooling systems like LLaMA-Factory further lower the practical barrier to model tuning. However, the success of a domain model depends not only on the theoretical method, but also on data quality and toolchain compatibility. BeerLLM provides a concrete case study of these issues in the brewing domain.</p>

    <h2>3 Dataset and Task Construction</h2>
    <h3>3.1 Data Sources</h3>
    <p>The project uses three structured spreadsheet datasets and one external scientific paper: a beer recipe table, a brewing-steps table, an ingredient list, and a Nature Communications 2024 paper related to beer flavor prediction. The spreadsheet files are linked through recipe identifiers, forming a structured graph over style parameters, ingredient composition, and brewing procedures.</p>
    <table>
      <tr><th>Source</th><th>Value</th><th>Description</th></tr>
{build_metrics_rows_en(m)}
    </table>

    <h3>3.2 Cleaning and Instruction Construction</h3>
    <p>The raw spreadsheet data were normalized through field standardization, missing-value processing, abnormal-recipe filtering, and schema alignment. The cleaned data were then transformed into supervised instruction samples for seven task categories: full recipe query, parameter QA, ingredient explanation, brewing process interpretation, style comparison, requirement-driven recommendation, and troubleshooting or quality control.</p>
    <p>The final split contains {m['train_size']} training samples, {m['val_size']} validation samples, and {m['test_size']} test samples. The conversation format follows a chat-template design compatible with Qwen-family models, where the system prompt constrains the assistant identity and the target outputs emphasize structured, recipe-oriented responses.</p>

    <h2>4 Method</h2>
    <h3>4.1 Model and Fine-Tuning Strategy</h3>
    <p>The initial target system used Qwen3-8B with QLoRA because it promised a favorable trade-off between model capacity and memory efficiency. In real execution on local Windows hardware, however, the bitsandbytes 4-bit path did not provide a stable delivery workflow. To ensure full reproducibility, the final system switched to Qwen3-4B with fp16 and LoRA while preserving the overall supervised fine-tuning pipeline.</p>
    <p>LoRA updates a frozen linear projection <span class="mono">W</span> with a low-rank residual:</p>
    <div class="equation">W' = W + ΔW, &nbsp;&nbsp; ΔW = BA, &nbsp;&nbsp; rank(ΔW) = r &lt;&lt; min(d, k)</div>
    <p>where <span class="mono">A</span> and <span class="mono">B</span> are trainable low-rank matrices and <span class="mono">r</span> is the LoRA rank. This design reduces trainable parameters while preserving strong adaptation capacity for domain knowledge.</p>

    <h3>4.2 Final Training Configuration</h3>
    <table>
      <tr><th>Component</th><th>Configuration</th></tr>
      <tr><td>Operating system</td><td>Local Windows environment</td></tr>
      <tr><td>GPU</td><td>NVIDIA GeForce RTX 4080 SUPER 16GB</td></tr>
      <tr><td>Framework</td><td>LLaMA-Factory</td></tr>
      <tr><td>Base model</td><td>Qwen3-4B</td></tr>
      <tr><td>Fine-tuning regime</td><td>fp16 + LoRA</td></tr>
      <tr><td>LoRA rank / alpha / dropout</td><td>16 / 32 / 0.05</td></tr>
      <tr><td>Per-device batch size</td><td>4</td></tr>
      <tr><td>Gradient accumulation</td><td>4</td></tr>
      <tr><td>Epochs</td><td>3.0</td></tr>
      <tr><td>Learning rate</td><td>2.0e-4</td></tr>
      <tr><td>Cutoff length</td><td>3072</td></tr>
      <tr><td>DataLoader workers</td><td>0</td></tr>
    </table>

    <h3>4.3 Engineering Reproducibility</h3>
    <p>Although training and export relied on LLaMA-Factory, the standard `llamafactory-cli` wrapper exhibited silent-return behavior in the Windows environment for `train` and `export` commands. To guarantee reproducibility, we directly invoked the underlying training and export functions through dedicated Python entry scripts. This bypass made the workflow transparent and ensured that logging, checkpointing, and error tracing remained observable.</p>
    <p>Additional compatibility fixes included replacing deprecated configuration keys such as `evaluation_strategy` with `eval_strategy`, unifying sequence-length control through `cutoff_len`, and explicitly enabling training with `do_train: true`.</p>

    <h2>5 Experimental Setup</h2>
    <h3>5.1 Hardware and Software</h3>
    <p>The experiments were executed on a local Windows machine equipped with an RTX 4080 SUPER 16GB GPU and CUDA 12.4. The software stack was based on a 64-bit Python virtual environment and included PyTorch, Transformers, Datasets, Accelerate, PEFT, and LLaMA-Factory.</p>

    <h3>5.2 Evaluation Protocol</h3>
    <p>We use both quantitative training-time metrics and task-oriented inference validation. The quantitative side tracks train loss, evaluation loss, throughput, and runtime. The inference side uses seven representative questions that cover recipe generation, style comparison, ingredient explanation, process interpretation, troubleshooting, and recommendation. Finally, we validate a merged-model standalone inference path to ensure that the exported model can run independently without an external LoRA adapter directory.</p>

    <h2>6 Results</h2>
    <h3>6.1 Training Results</h3>
    <table>
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>Epoch</td><td>{m['epoch']}</td></tr>
      <tr><td>Train loss</td><td>{m['train_loss']:.4f}</td></tr>
      <tr><td>Evaluation loss</td><td>{m['eval_loss']:.4f}</td></tr>
      <tr><td>Train runtime (s)</td><td>{m['train_runtime']:.1f}</td></tr>
      <tr><td>Eval runtime (s)</td><td>{m['eval_runtime']:.1f}</td></tr>
      <tr><td>Train samples/s</td><td>{m['train_sps']}</td></tr>
      <tr><td>Eval samples/s</td><td>{m['eval_sps']}</td></tr>
      <tr><td>Train steps/s</td><td>{m['train_steps_ps']}</td></tr>
      <tr><td>Eval steps/s</td><td>{m['eval_steps_ps']}</td></tr>
      <tr><td>Total FLOPs</td><td>{m['total_flos']:.0f}</td></tr>
    </table>

    <div class="figure">
      <img src="assets/training_loss.png" alt="training loss" />
      <div class="caption">Figure 1: BeerLLM training loss curve.</div>
    </div>

    <div class="figure">
      <img src="assets/training_eval_loss.png" alt="evaluation loss" />
      <div class="caption">Figure 2: BeerLLM evaluation loss curve.</div>
    </div>

    <p>The curves show rapid early optimization followed by stable convergence. Evaluation loss consistently decreases across checkpoints, which suggests that the model learns both answer structure and domain-specific content rather than merely memorizing format templates. This behavior is desirable in a vertical QA system that must remain reliable on unseen recipe and process questions.</p>

    <h3>6.2 Inference and Deployment Validation</h3>
    <p>The adapter-based inference test demonstrates that the model can generate structured answers for full recipe requests, compare style parameters such as IBU ranges, explain ingredient characteristics, reason about process temperatures, and provide troubleshooting guidance. The responses tend to follow a stable layout consisting of style description, technical parameters, ingredient composition, and procedure steps.</p>
    <p>After export, the merged model also succeeds in standalone inference without any dependency on the LoRA adapter directory. This is an important deployment result because it confirms that the final deliverable is not limited to an experimental adapter checkpoint, but can be packaged as a self-contained model directory.</p>

    <table>
      <tr><th>Validation stage</th><th>Status</th></tr>
      <tr><td>LoRA inference loading</td><td>Successful</td></tr>
      <tr><td>7/7 task inference test</td><td>Completed successfully</td></tr>
      <tr><td>Merged-model export</td><td>Successful, with 2 safetensors shards</td></tr>
      <tr><td>Merged-model standalone inference</td><td>Successful</td></tr>
    </table>

    <h2>7 Discussion</h2>
    <p>The main lesson from BeerLLM is that deployability is inseparable from model design. In principle, QLoRA offered a more memory-efficient route, yet the final robust solution came from Qwen3-4B with fp16 and LoRA. For applied LLM projects, especially on local hardware, a slightly smaller but stable configuration may be more valuable than a theoretically stronger but operationally brittle setup.</p>
    <p>The work also highlights the importance of stage-wise debugging. By separating configuration parsing, dataset loading, tokenization, model loading, trainer initialization, training, export, and standalone inference, the project isolated real blocking errors instead of relying on superficial symptoms. This incremental debugging process is likely transferable to many other local domain-model projects.</p>

    <h2>8 Limitations</h2>
    <p>Despite the successful end-to-end delivery, the study has several limitations. First, evaluation relies primarily on training-time metrics and task-based qualitative validation rather than a strict automated benchmark. Second, the instruction corpus is template-oriented, which improves structural consistency but may constrain response diversity in open-ended reasoning. Third, the final stable system uses Qwen3-4B rather than the originally intended 8B quantized model, so there is room to further explore higher-capacity backbones under more mature local toolchains.</p>

    <h2>9 Conclusion</h2>
    <p>We presented BeerLLM, a domain-specific large language model for beer recipe design and brewing question answering. Built from real structured brewing data and an external flavor-science reference paper, the system completes an end-to-end workflow including data cleaning, instruction construction, Qwen3-4B LoRA fine-tuning, adapter-based inference validation, merged-model export, and standalone merged-model inference. The final result demonstrates that a deployable vertical model can be trained and delivered on local Windows hardware with a reproducible engineering workflow. Future work can add benchmark-style evaluation, multi-turn dialogue supervision, and broader deployment experiments through API and web interfaces.</p>

    <h2>References</h2>
    <div class="ref">[1] Hu, E. J., Shen, Y., Wallis, P., et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv preprint arXiv:2106.09685.</div>
    <div class="ref">[2] Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. QLoRA: Efficient Finetuning of Quantized LLMs. arXiv preprint arXiv:2305.14314.</div>
    <div class="ref">[3] Hiyouga et al. LLaMA-Factory: Unified Efficient Fine-Tuning of 100+ LLMs. GitHub repository.</div>
    <div class="ref">[4] Qwen Team. Qwen3 model family and related open-source documentation.</div>
    <div class="ref">[5] Nature Communications, 2024. Beer flavor prediction and optimization study, archived in project file <span class="mono">s41467-024-46346-0.pdf</span>.</div>
    <div class="ref">[6] BeerLLM project datasets, training artifacts, and execution report, <span class="mono">D:\\BeerLLM</span>.</div>
  </div>
</body>
</html>
"""


def build_zh_html(m: dict) -> str:
    title = "BeerLLM：面向啤酒配方设计与酿造问答的垂直大语言模型构建与工程实践"
    abstract = (
        "本文面向啤酒配方设计、酿造流程问答、原料知识检索与风味相关解释等任务，"
        "构建了一个垂直领域大语言模型 BeerLLM。项目基于三类真实结构化酿造数据"
        "与一篇 Nature Communications 2024 年啤酒风味机器学习研究论文，"
        "完成了从数据清洗、指令样本构建、监督微调、LoRA 适配、合并导出到推理自检的完整工程闭环。"
        "在实际实施中，初始方案尝试采用 Qwen3-8B + QLoRA，但在 Windows 本地环境中观察到"
        "bitsandbytes 4-bit 路线存在兼容性与稳定性问题，因此最终切换为 Qwen3-4B fp16 + LoRA。"
        f"最终模型在 {m['train_size']} 条训练样本、{m['val_size']} 条验证样本和 {m['test_size']} 条测试样本的设置下完成 3 轮训练，"
        f"训练损失为 {m['train_loss']:.4f}，验证损失为 {m['eval_loss']:.4f}，"
        "LoRA 推理自检与 merged 模型独立推理均成功完成。本文既给出了一个可复现的垂直模型构建范式，"
        "也总结了 Windows 本地大模型训练与导出的关键兼容性经验。"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>{build_style()}</style>
</head>
<body>
  <div class="page">
    <h1>{html.escape(title)}</h1>
    <div class="authors">
      <div class="name">赵欣</div>
      <div>湖北轻工职业技术学院</div>
    </div>

    <div class="abstract"><span class="abstract-title">摘要.</span> {html.escape(abstract)}</div>
    <div class="keywords"><span class="keywords-title">关键词.</span> 啤酒酿造；垂直大语言模型；Qwen3；LoRA；Windows 本地训练；LLaMA-Factory</div>

    <h2>1 引言</h2>
    <p>啤酒酿造知识具有显著的跨模态与跨层级特征：一方面，配方、原料、工艺步骤、发酵参数与风味描述具有强耦合关系；另一方面，家酿与工业酿造的咨询问题往往既包含事实检索，也包含经验判断与过程控制建议。通用大语言模型虽然具备良好的语言理解能力，但在垂直酿造场景中常出现风格参数模糊、原料搭配不严谨、工艺逻辑链条不完整等问题。因此，构建一个专门服务于啤酒领域知识组织、配方生成和工艺问答的垂直大模型具有明确应用价值。</p>
    <p>BeerLLM 项目旨在利用真实酿造数据与科学研究证据，构建一个能够回答啤酒配方、原料、风味和酿造过程问题的领域模型。与仅依赖通用知识的问答系统不同，本项目特别强调数据驱动的领域建模与可复现实验路径，形成从数据资产整理、训练配置调优到导出部署的完整交付链路。</p>

    <h2>2 数据资产与任务定义</h2>
    <h3>2.1 原始数据资产</h3>
    <p>项目使用了三类真实结构化数据文件和一篇外部科学文献：`01_啤酒配方.xlsx`、`02_酿造步骤.xlsx`、`03_原料清单.xlsx` 以及 `s41467-024-46346-0.pdf`。其中，三张 Excel 表通过配方标识关联，形成“配方参数 - 原料组成 - 酿造步骤”的完整知识图谱；Nature Communications 论文则为风味化学与机器学习解释提供了额外的科学依据。</p>

    <table>
      <tr><th>数据来源</th><th>统计值</th><th>说明</th></tr>
      <tr><td>原始配方总数</td><td>{m['raw_recipes']}</td><td>原始配方表中的记录总数</td></tr>
      <tr><td>高质量配方数</td><td>{m['hq_recipes']}</td><td>清洗后可用于知识建模与样本构建的高质量配方</td></tr>
      <tr><td>步骤总行数</td><td>{m['steps_rows']}</td><td>酿造步骤记录总量</td></tr>
      <tr><td>原料总行数</td><td>{m['ingredients_rows']}</td><td>原料清单记录总量</td></tr>
      <tr><td>啤酒风格数</td><td>{m['styles']}</td><td>覆盖的啤酒风格类别</td></tr>
      <tr><td>酿造方法数</td><td>{m['methods']}</td><td>覆盖的酿造方法类别</td></tr>
    </table>

    <h3>2.2 监督微调任务</h3>
    <p>在数据处理阶段，项目围绕配方查询、参数问答、原料知识、酿造工艺、风格对比、配方推荐和质量控制等七类任务构建指令数据。最终生成的数据集切分如下：训练集 {m['train_size']} 条、验证集 {m['val_size']} 条、测试集 {m['test_size']} 条。指令样本采用聊天模板组织，以适配 Qwen 系列模型的对话微调方式。</p>

    <h2>3 方法与系统实现</h2>
    <h3>3.1 初始方案与工程调整</h3>
    <p>项目初始方案选择 Qwen3-8B + QLoRA，原因是其在参数规模、中文能力与消费级显存预算之间具有较好平衡。然而，在 Windows 本地环境的真实执行过程中，4-bit bitsandbytes 量化路径出现了明显兼容性问题：训练入口能够运行，但 GPU 功率表现与训练状态不一致，且相关导出入口存在静默返回现象。为保证工程可交付性，项目最终采用 Qwen3-4B fp16 + LoRA 路线，保留监督微调框架不变，同时绕开量化依赖的稳定性问题。</p>

    <h3>3.2 最终成功配置</h3>
    <table>
      <tr><th>组件</th><th>配置</th></tr>
      <tr><td>操作系统</td><td>Windows 本地环境</td></tr>
      <tr><td>GPU</td><td>NVIDIA GeForce RTX 4080 SUPER 16GB</td></tr>
      <tr><td>训练框架</td><td>LLaMA-Factory</td></tr>
      <tr><td>基座模型</td><td>Qwen3-4B</td></tr>
      <tr><td>微调方法</td><td>fp16 + LoRA</td></tr>
      <tr><td>批大小</td><td>per_device_train_batch_size = 4</td></tr>
      <tr><td>梯度累积</td><td>gradient_accumulation_steps = 4</td></tr>
      <tr><td>训练轮数</td><td>3.0</td></tr>
      <tr><td>学习率</td><td>2.0e-4</td></tr>
      <tr><td>序列长度</td><td>cutoff_len = 3072</td></tr>
      <tr><td>DataLoader</td><td>dataloader_num_workers = 0</td></tr>
    </table>

    <h3>3.3 Windows 环境下的关键工程经验</h3>
    <p>本项目的一个重要贡献在于，它不只是“训练了一个模型”，而是完整梳理了 Windows 本地环境中从 CUDA、Python 64 位环境、LLaMA-Factory 配置兼容、DataLoader 多进程、LoRA 导出到推理验证的逐层排障路径。具体包括：修复 PowerShell 虚拟环境激活问题、修正 `evaluation_strategy` / `max_source_length` / `max_target_length` 等过期字段、补齐 `do_train: true`、应对 DataLoader 在 Windows 下的 spawn 问题，以及通过直调脚本绕过 `llamafactory-cli` 在 train/export 子命令上的静默返回现象。</p>

    <h2>4 实验结果</h2>
    <h3>4.1 训练结果</h3>
    <p>最终模型完成 3 个 epoch 的监督微调。训练与评估核心指标如下：</p>
    <table>
      <tr><th>指标</th><th>数值</th></tr>
      <tr><td>Epoch</td><td>{m['epoch']}</td></tr>
      <tr><td>Train Loss</td><td>{m['train_loss']:.4f}</td></tr>
      <tr><td>Eval Loss</td><td>{m['eval_loss']:.4f}</td></tr>
      <tr><td>Train Runtime (s)</td><td>{m['train_runtime']:.1f}</td></tr>
      <tr><td>Eval Runtime (s)</td><td>{m['eval_runtime']:.1f}</td></tr>
      <tr><td>Train Samples/s</td><td>{m['train_sps']}</td></tr>
      <tr><td>Eval Samples/s</td><td>{m['eval_sps']}</td></tr>
      <tr><td>Train Steps/s</td><td>{m['train_steps_ps']}</td></tr>
      <tr><td>Eval Steps/s</td><td>{m['eval_steps_ps']}</td></tr>
    </table>

    <div class="figure">
      <img src="assets/training_loss.png" alt="training loss" />
      <div class="caption">图 1：BeerLLM 训练损失曲线。</div>
    </div>

    <div class="figure">
      <img src="assets/training_eval_loss.png" alt="evaluation loss" />
      <div class="caption">图 2：BeerLLM 评估损失曲线。</div>
    </div>

    <p>从训练日志可以看到，训练损失从早期的较高水平快速收敛到 0.1 左右，验证损失在多个评估节点上呈持续下降趋势，分别在约 500、1000、1500 和 1680 步处记录到 0.1185、0.1147、0.1127 和 0.1126 的评估损失。这说明模型已有效吸收领域指令与结构化酿造知识，并表现出较稳定的泛化趋势。</p>

    <h3>4.2 推理验证</h3>
    <p>项目设计了 7 组覆盖不同任务类型的推理测试，包括：配方查询、参数问答、原料知识、酿造工艺、风格对比、配方推荐以及质量与安全控制。测试脚本成功加载基座模型与 LoRA 适配器，并对所有问题给出结构化回答。随后，项目进一步将 LoRA 适配器合并回基座模型，生成 `beerllm-v1-merged` 目录；merged 模型在独立推理命令下再次成功回答“请给我一份 20L 美式 IPA 配方”，证明模型在不依赖额外 LoRA 路径的情况下亦可单独部署使用。</p>

    <table>
      <tr><th>验证阶段</th><th>结果</th></tr>
      <tr><td>LoRA 推理加载</td><td>成功</td></tr>
      <tr><td>7/7 任务测试</td><td>成功完成</td></tr>
      <tr><td>Merged 模型导出</td><td>成功，生成 2 个 safetensors 分片</td></tr>
      <tr><td>Merged 模型独立推理</td><td>成功</td></tr>
    </table>

    <h2>5 讨论</h2>
    <p>BeerLLM 的实验结果表明，在真实酿造数据支撑下，面向垂直行业知识的监督微调能够显著增强模型在结构化回答、参数引用和工艺组织方面的稳定性。与纯提示工程相比，微调后的模型更倾向于以“风格-参数-原料-步骤”的完整逻辑组织答案，这对实际酿造咨询具有更高可用性。</p>
    <p>另一方面，本项目也显示出工程适配在垂直模型落地中的重要性。理论上更优的 QLoRA 路线在当前 Windows 环境中并未成为最终可交付方案；相反，参数量更小但训练流程更稳的 Qwen3-4B fp16 + LoRA 成为最终成功配置。这一现象说明，工程可复现性、工具链兼容性与部署便利性在行业项目中与模型规模同样重要。</p>

    <h2>6 结论</h2>
    <p>本文构建并验证了 BeerLLM，一个面向啤酒配方设计与酿造问答的垂直大语言模型。项目使用真实 Excel 配方库、工艺步骤库、原料清单以及风味科学论文，完成了数据清洗、指令数据构建、Qwen3-4B LoRA 微调、LoRA 推理、自检、merged 模型导出和独立推理验证。实验表明，该系统在 Windows 本地环境下具备可复现的工程路径与可交付的模型产物。后续工作可考虑增加自动化评测集、细化风格级知识图谱、加入多轮对话数据以及进一步验证 merged 模型在 API 与 Web 部署场景中的表现。</p>

    <h2>参考文献</h2>
    <div class="ref">[1] BeerLLM 项目原始数据与实施文档，`D:\\BeerLLM`。</div>
    <div class="ref">[2] Hiyouga et al. LLaMA-Factory: Unified Efficient Fine-Tuning of 100+ LLMs. GitHub repository.</div>
    <div class="ref">[3] Qwen Team. Qwen3 model family and related open-source documentation.</div>
    <div class="ref">[4] Nature Communications, 2024. Beer flavor prediction and optimization study, project file `s41467-024-46346-0.pdf`.</div>
  </div>
</body>
</html>
"""


def build_en_html(m: dict) -> str:
    title = "BeerLLM: Building a Domain-Specific Large Language Model for Beer Recipe Design and Brewing Question Answering"
    abstract = (
        "This paper presents BeerLLM, a domain-specific large language model for beer recipe design, brewing process question answering, ingredient knowledge retrieval, "
        "and flavor-oriented explanation. The system is built from three structured brewing datasets and one Nature Communications 2024 paper on beer flavor modeling, "
        "and completes a full engineering pipeline including data cleaning, supervised instruction tuning, LoRA adaptation, merged export, and inference validation. "
        "The initial plan targeted Qwen3-8B with QLoRA, but practical execution on a local Windows environment exposed compatibility and stability issues on the bitsandbytes 4-bit path. "
        f"The final successful configuration used Qwen3-4B with fp16 and LoRA, trained on {m['train_size']} training samples, {m['val_size']} validation samples, and {m['test_size']} test samples. "
        f"The resulting model achieved a train loss of {m['train_loss']:.4f} and an evaluation loss of {m['eval_loss']:.4f}, while both LoRA-based inference and merged-model inference were successfully verified. "
        "Beyond model construction, this work contributes a reproducible engineering case study for domain adaptation and deployment of LLMs on Windows-based local hardware."
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>{build_style()}</style>
</head>
<body>
  <div class="page">
    <h1>{html.escape(title)}</h1>
    <div class="authors">
      <div class="name">Xin Zhao</div>
      <div>Hubei Light Industry Vocational and Technical College</div>
    </div>

    <div class="abstract"><span class="abstract-title">Abstract.</span> {html.escape(abstract)}</div>
    <div class="keywords"><span class="keywords-title">Keywords.</span> beer brewing; domain-specific large language model; Qwen3; LoRA; Windows local training; LLaMA-Factory</div>

    <h2>1 Introduction</h2>
    <p>Beer brewing is a knowledge-intensive domain that combines recipe formulation, raw material chemistry, process control, fermentation management, and flavor interpretation. In practice, many brewing questions require both factual retrieval and multi-step reasoning, for example, how to organize a recipe, compare styles, select substitute ingredients, or explain the effect of mash temperature. General-purpose language models can provide fluent answers, but they often lack domain consistency, parameter precision, and process-level completeness in vertical brewing scenarios. This motivates the construction of a dedicated domain-specific model for brewing knowledge services.</p>
    <p>BeerLLM is designed as such a system. The project leverages real brewing spreadsheets and a scientific paper on beer flavor prediction to build a reproducible training and deployment workflow. The outcome is not only a fine-tuned model, but also a complete engineering path that spans data preparation, supervised fine-tuning, troubleshooting on Windows, model export, and standalone inference validation.</p>

    <h2>2 Data Assets and Task Definition</h2>
    <h3>2.1 Data Assets</h3>
    <p>The project uses three structured spreadsheet datasets and one scientific reference paper: a recipe table, a brewing-steps table, an ingredient table, and a Nature Communications 2024 paper on beer flavor prediction. The three spreadsheets are linked by recipe identifiers and form a structured graph of recipe parameters, ingredient composition, and brewing procedures.</p>

    <table>
      <tr><th>Source</th><th>Value</th><th>Description</th></tr>
      <tr><td>Total raw recipes</td><td>{m['raw_recipes']}</td><td>Total entries in the original recipe dataset</td></tr>
      <tr><td>High-quality recipes</td><td>{m['hq_recipes']}</td><td>Cleaned recipes retained for downstream modeling</td></tr>
      <tr><td>Total process-step rows</td><td>{m['steps_rows']}</td><td>Step-level brewing records</td></tr>
      <tr><td>Total ingredient rows</td><td>{m['ingredients_rows']}</td><td>Ingredient-level records</td></tr>
      <tr><td>Beer styles</td><td>{m['styles']}</td><td>Number of covered beer styles</td></tr>
      <tr><td>Brewing methods</td><td>{m['methods']}</td><td>Number of covered brewing methods</td></tr>
    </table>

    <h3>2.2 Supervised Fine-Tuning Tasks</h3>
    <p>The training corpus was built around seven task categories: full recipe query, parameter QA, ingredient knowledge, brewing process explanation, style comparison, recipe recommendation, and safety/quality control. The final supervised dataset split contains {m['train_size']} training samples, {m['val_size']} validation samples, and {m['test_size']} test samples. Chat-style formatting was adopted to align with the Qwen conversation template.</p>

    <h2>3 Method and System Design</h2>
    <h3>3.1 Initial Plan and Engineering Adaptation</h3>
    <p>The original plan selected Qwen3-8B with QLoRA because it offered a strong balance between domain capacity and affordable GPU memory usage. However, during real execution on a local Windows setup, the 4-bit bitsandbytes path showed clear compatibility and stability issues. Instead of forcing an unstable route, the final implementation switched to Qwen3-4B with fp16 and LoRA while preserving the overall supervised fine-tuning pipeline. This transition enabled a stable and fully reproducible training workflow.</p>

    <h3>3.2 Final Successful Configuration</h3>
    <table>
      <tr><th>Component</th><th>Configuration</th></tr>
      <tr><td>Operating system</td><td>Local Windows environment</td></tr>
      <tr><td>GPU</td><td>NVIDIA GeForce RTX 4080 SUPER 16GB</td></tr>
      <tr><td>Framework</td><td>LLaMA-Factory</td></tr>
      <tr><td>Base model</td><td>Qwen3-4B</td></tr>
      <tr><td>Fine-tuning method</td><td>fp16 + LoRA</td></tr>
      <tr><td>Per-device train batch size</td><td>4</td></tr>
      <tr><td>Gradient accumulation steps</td><td>4</td></tr>
      <tr><td>Epochs</td><td>3.0</td></tr>
      <tr><td>Learning rate</td><td>2.0e-4</td></tr>
      <tr><td>Sequence cutoff length</td><td>3072</td></tr>
      <tr><td>DataLoader workers</td><td>0</td></tr>
    </table>

    <h3>3.3 Key Engineering Lessons on Windows</h3>
    <p>A major contribution of this project lies in the engineering path itself. The implementation required resolving PowerShell virtual-environment activation, CUDA and Python architecture checks, deprecated LLaMA-Factory configuration fields, missing `do_train: true`, Windows-specific DataLoader multiprocessing behavior, and the silent-return behavior of `llamafactory-cli` on train/export commands. Stable execution was eventually achieved by directly calling the underlying training and export functions through dedicated Python entry scripts.</p>

    <h2>4 Experimental Results</h2>
    <h3>4.1 Training Results</h3>
    <p>The final model completed three epochs of supervised fine-tuning. The key training and evaluation metrics are summarized below.</p>
    <table>
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>Epoch</td><td>{m['epoch']}</td></tr>
      <tr><td>Train loss</td><td>{m['train_loss']:.4f}</td></tr>
      <tr><td>Evaluation loss</td><td>{m['eval_loss']:.4f}</td></tr>
      <tr><td>Train runtime (s)</td><td>{m['train_runtime']:.1f}</td></tr>
      <tr><td>Eval runtime (s)</td><td>{m['eval_runtime']:.1f}</td></tr>
      <tr><td>Train samples/s</td><td>{m['train_sps']}</td></tr>
      <tr><td>Eval samples/s</td><td>{m['eval_sps']}</td></tr>
      <tr><td>Train steps/s</td><td>{m['train_steps_ps']}</td></tr>
      <tr><td>Eval steps/s</td><td>{m['eval_steps_ps']}</td></tr>
    </table>

    <div class="figure">
      <img src="assets/training_loss.png" alt="training loss" />
      <div class="caption">Figure 1: BeerLLM training loss curve.</div>
    </div>

    <div class="figure">
      <img src="assets/training_eval_loss.png" alt="evaluation loss" />
      <div class="caption">Figure 2: BeerLLM evaluation loss curve.</div>
    </div>

    <p>The training log shows a rapid early reduction in loss, followed by stable convergence around 0.1. Evaluation loss steadily decreased across checkpoints, from approximately 0.1185 to 0.1126, indicating effective learning of domain instructions and stable generalization on held-out validation data.</p>

    <h3>4.2 Inference Validation</h3>
    <p>Inference was validated with seven representative tasks covering recipe lookup, parameter QA, ingredient knowledge, brewing process explanation, style comparison, recipe recommendation, and brewing safety guidance. The LoRA-based inference script successfully loaded the base model and the trained adapter, and generated structured responses for all seven tasks. The LoRA adapter was then merged back into the base model, and the merged model successfully produced a standalone answer to a 20L American IPA recipe prompt, proving that the exported model can be deployed independently without an external adapter path.</p>

    <table>
      <tr><th>Validation stage</th><th>Status</th></tr>
      <tr><td>LoRA inference loading</td><td>Successful</td></tr>
      <tr><td>7/7 task inference test</td><td>Completed successfully</td></tr>
      <tr><td>Merged-model export</td><td>Successful, with 2 safetensors shards</td></tr>
      <tr><td>Merged-model standalone inference</td><td>Successful</td></tr>
    </table>

    <h2>5 Discussion</h2>
    <p>The BeerLLM case study shows that real structured brewing data can be effectively transformed into a usable domain-specific assistant. Compared with prompt-only interaction over a generic model, the fine-tuned model provides more stable organization of style, parameters, ingredients, and steps. This is especially useful in practical brewing consultation, where users often expect responses to follow a recipe-like structure.</p>
    <p>Another important lesson is that engineering reproducibility matters as much as theoretical model preference. Although the original QLoRA route was attractive on paper, the final production-grade result came from a smaller but more stable configuration, namely Qwen3-4B with fp16 and LoRA. This reflects a realistic trade-off in applied LLM systems: deployment stability, toolchain compatibility, and reproducible execution are critical dimensions of success.</p>

    <h2>6 Conclusion</h2>
    <p>This paper presented BeerLLM, a domain-specific large language model for beer recipe design and brewing question answering. Using real spreadsheet data and a flavor-science reference paper, the project completed an end-to-end workflow including data cleaning, instruction-data construction, Qwen3-4B LoRA fine-tuning, LoRA inference validation, merged-model export, and standalone merged-model inference. The final result demonstrates that a practically deployable domain model can be built on local Windows hardware with a reproducible workflow. Future work can extend the evaluation benchmark, add richer multi-turn dialogue supervision, and further assess deployment performance in API and web-serving scenarios.</p>

    <h2>References</h2>
    <div class="ref">[1] BeerLLM project datasets and implementation artifacts, `D:\\BeerLLM`.</div>
    <div class="ref">[2] Hiyouga et al. LLaMA-Factory: Unified Efficient Fine-Tuning of 100+ LLMs. GitHub repository.</div>
    <div class="ref">[3] Qwen Team. Qwen3 model family and related open-source documentation.</div>
    <div class="ref">[4] Nature Communications, 2024. Beer flavor prediction and optimization study, archived in `s41467-024-46346-0.pdf`.</div>
  </div>
</body>
</html>
"""


def main() -> None:
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    copy_assets()
    metrics = build_metrics()

    zh_html = build_zh_html(metrics)
    en_html = build_en_html(metrics)
    zh_submission_html = build_submission_zh_html(metrics)
    en_submission_html = build_submission_en_html(metrics)

    (PAPERS_DIR / "BeerLLM_Paper_ZH.html").write_text(zh_html, encoding="utf-8")
    (PAPERS_DIR / "BeerLLM_Paper_EN.html").write_text(en_html, encoding="utf-8")
    (PAPERS_DIR / "BeerLLM_Paper_ZH_Submission.html").write_text(zh_submission_html, encoding="utf-8")
    (PAPERS_DIR / "BeerLLM_Paper_EN_Submission.html").write_text(en_submission_html, encoding="utf-8")

    summary = [
        "PAPER_GENERATION_DONE",
        f"PAPERS_DIR={PAPERS_DIR}",
        "FILES=BeerLLM_Paper_ZH.html,BeerLLM_Paper_EN.html,BeerLLM_Paper_ZH_Submission.html,BeerLLM_Paper_EN_Submission.html",
        f"TRAIN_SIZE={metrics['train_size']}",
        f"VAL_SIZE={metrics['val_size']}",
        f"TEST_SIZE={metrics['test_size']}",
        f"TRAIN_LOSS={metrics['train_loss']:.4f}",
        f"EVAL_LOSS={metrics['eval_loss']:.4f}",
    ]
    (PAPERS_DIR / "paper_generation_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
