from __future__ import annotations



import os
import re
import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import List, Dict, Optional, Literal, TypedDict, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langchain_community.embeddings import DashScopeEmbeddings

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "deepseek-chat")

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
FORCE_REINDEX = os.getenv("FORCE_REINDEX", "false").lower() == "true"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "library"
VECTOR_DIR = BASE_DIR / "vector_dbs"

STANDARDS_DIR = DATA_DIR / "standards"
EXPERIMENTS_DIR = DATA_DIR / "experiments"
STANDARDS_DB_DIR = VECTOR_DIR / "standards"
EXPERIMENTS_DB_DIR = VECTOR_DIR / "experiments"

MACHINE_PROFILE_PATH = BASE_DIR / "machine_profile.json"

if not DEEPSEEK_API_KEY:
    raise ValueError("缺少 OPENAI_API_KEY，请先写入 .env")

# 1. Schema
# =========================================================

class FeatureState(BaseModel):
    process: Literal["IJP", "DIW", "AJP", "UNKNOWN"] = "UNKNOWN"
    material: Optional[str] = None
    substrate: Optional[str] = None
    geometry_type: Optional[str] = None
    is_curved_surface: bool = False
    is_multilayer: bool = False
    has_vertical_interconnect: bool = False
    target_linewidth_um: Optional[float] = None
    target_spacing_um: Optional[float] = None
    target_thickness_um: Optional[float] = None
    target_resistance_ohm: Optional[float] = None
    target_sheet_res_ohm_sq: Optional[float] = None
    region_semantics: List[str] = Field(default_factory=list)
    risk_hints: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str
    source_name: str
    source_db: Literal["standards", "experiments"]
    page: Optional[int] = None
    snippet: str

class SoftPriorItem(BaseModel):
    parameter: str
    value: str
    reason: str
    evidence_ids: List[str] = Field(default_factory=list)
class ParamState(BaseModel):
    hard_constraints: List[str] = Field(default_factory=list)
    soft_priors: List[SoftPriorItem] = Field(default_factory=list)
    candidate_windows: Dict[str, str] = Field(default_factory=dict)
    recommended_recipe: Dict[str, str] = Field(default_factory=dict)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    uncertainty_points: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)



class RegionPlanItem(BaseModel):
    region_id: str
    semantic: str
    parameter_overrides: Dict[str, object] = Field(default_factory=dict)
    notes: str = ""


class ToolpathStrategyItem(BaseModel):
    strategy: str
    regions: List[str] = Field(default_factory=list)
    parameters: Dict[str, object] = Field(default_factory=dict)
    notes: str = ""


class ProcessActionItem(BaseModel):
    action: str
    parameters: Dict[str, object] = Field(default_factory=dict)
    notes: str = ""


class CuringScheduleItem(BaseModel):
    step: str
    temperature_c: Optional[float] = None
    time_min: Optional[float] = None
    purpose: str = ""


class MaintenanceActionItem(BaseModel):
    action: str
    frequency: str = ""
    parameters: Dict[str, object] = Field(default_factory=dict)
    notes: str = ""


class ExternalToolCallItem(BaseModel):
    tool: str
    call: str
    inputs: List[str] = Field(default_factory=list)
    outputs: List[str] = Field(default_factory=list)
    notes: str = ""


class OutputArtifactItem(BaseModel):
    artifact: str
    format: str
    contents: List[str] = Field(default_factory=list)


class PlanState(BaseModel):
    region_plan: List[RegionPlanItem] = Field(default_factory=list)
    toolpath_strategy: List[ToolpathStrategyItem] = Field(default_factory=list)
    process_action_chain: List[ProcessActionItem] = Field(default_factory=list)
    curing_schedule: List[CuringScheduleItem] = Field(default_factory=list)
    maintenance_actions: List[MaintenanceActionItem] = Field(default_factory=list)
    external_tool_calls: List[ExternalToolCallItem] = Field(default_factory=list)
    output_artifacts: List[OutputArtifactItem] = Field(default_factory=list)


class FinalOutput(BaseModel):
    feature_state: FeatureState
    param_state: ParamState
    plan_state: PlanState
    explanation: str


class AppState(TypedDict, total=False):
    user_query: str
    machine_profile: Dict
    feature_state: FeatureState
    param_state: ParamState
    plan_state: PlanState
    explanation: str
    final_output: FinalOutput


T = TypeVar("T", bound=BaseModel)


# =========================================================
# 2. LLM 初始化
# =========================================================

# DeepSeek: 用 json_object 模式做 JSON 输出
# 说明：prompt 里必须显式要求 JSON，并给出字段结构
json_llm = ChatOpenAI(
    model=DEFAULT_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
    max_tokens=3000,
    model_kwargs={
        "response_format": {"type": "json_object"}
    },
)

# 解释模块不强制 JSON
text_llm = ChatOpenAI(
    model=DEFAULT_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
    max_tokens=3000,
)

# 2. LLM 初始化
# =========================================================

# DeepSeek: 用 json_object 模式做 JSON 输出
# 说明：prompt 里必须显式要求 JSON，并给出字段结构
json_llm = ChatOpenAI(
    model=DEFAULT_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
    max_tokens=3000,
    model_kwargs={
        "response_format": {"type": "json_object"}
    },
)

# 解释模块不强制 JSON
text_llm = ChatOpenAI(
    model=DEFAULT_MODEL,
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
    temperature=0,
    max_tokens=3000,
)

# 3. Prompt
# =========================================================

FEATURE_SYSTEM = """
你是 FeatureAgent，负责喷墨电子增材制造任务的特征抽取。
你必须只返回 JSON，不能输出 Markdown，不能输出代码块。

目标：
1. 识别工艺类型：IJP / DIW / AJP / UNKNOWN
2. 识别材料、基材、几何类型
3. 识别是否曲面、是否多层、是否有垂直互连
4. 抽取目标指标：线宽、间距、厚度、电阻/方阻
5. 抽取区域语义：trace、pad、plane、via、keepout、dielectric cover
6. 抽取风险提示与缺失信息

严格返回下面这个 JSON 结构：
{
  "process": "IJP",
  "material": null,
  "substrate": null,
  "geometry_type": null,
  "is_curved_surface": false,
  "is_multilayer": false,
  "has_vertical_interconnect": false,
  "target_linewidth_um": null,
  "target_spacing_um": null,
  "target_thickness_um": null,
  "target_resistance_ohm": null,
  "target_sheet_res_ohm_sq": null,
  "region_semantics": [],
  "risk_hints": [],
  "missing_information": []
}
"""

PARAM_SYSTEM = """
你是 ParamAgent，负责喷墨电子增材制造中的参数候选生成与依据汇聚。
你必须只返回 JSON，不能输出 Markdown，不能输出代码块。

规则：
1. standards_context 优先作为 hard_constraints
2. experiments_context 只能作为 soft_priors、趋势依据或经验窗口，不能覆盖硬约束
3. soft_priors 必须是对象列表，每个对象包含：
   - parameter
   - value
   - reason
   - evidence_ids
4. evidence 必须是对象列表
5. 若信息不足，必须列出 missing_information

返回 JSON 结构：
{
  "hard_constraints": [],
  "soft_priors": [
    {
      "parameter": "",
      "value": "",
      "reason": "",
      "evidence_ids": []
    }
  ],
  "candidate_windows": {},
  "recommended_recipe": {},
  "evidence": [],
  "uncertainty_points": [],
  "missing_information": []
}
"""

PLANNER_SYSTEM = """
你是 PlannerAgent，负责将 FeatureState 与 ParamState 转换为可执行的工艺动作链与路径规划策略。
你必须只返回 JSON，不能输出 Markdown，不能输出代码块。

你的任务：
1. 根据区域语义，为不同区域分配参数 override
2. 给出路径策略：轮廓优先、线性填充、螺旋、偏置、分层顺序、via 处理顺序等
3. 生成工艺动作链：打印、预固化、后固化、补墨、刮墨、喷孔检查、后处理
4. 保证规划不违反 MachineProfile 与 ParamState 的硬约束
5. 将需要外部几何工具支持的地方写到 external_tool_calls

返回 JSON 结构如下：

{
  "region_plan": [
    {
      "region_id": "",
      "semantic": "",
      "parameter_overrides": {},
      "notes": ""
    }
  ],
  "toolpath_strategy": [
    {
      "strategy": "",
      "regions": [],
      "parameters": {},
      "notes": ""
    }
  ],
  "process_action_chain": [
    {
      "action": "",
      "parameters": {},
      "notes": ""
    }
  ],
  "curing_schedule": [
    {
      "step": "",
      "temperature_c": null,
      "time_min": null,
      "purpose": ""
    }
  ],
  "maintenance_actions": [
    {
      "action": "",
      "frequency": "",
      "parameters": {},
      "notes": ""
    }
  ],
  "external_tool_calls": [
    {
      "tool": "",
      "call": "",
      "inputs": [],
      "outputs": [],
      "notes": ""
    }
  ],
  "output_artifacts": [
    {
      "artifact": "",
      "format": "",
      "contents": []
    }
  ]
}
"""

EXPLAIN_SYSTEM = """
你是 ExplainAgent，负责对参数与路径规划结果生成可追溯解释。

解释结构必须包含三层：
1. 证据层：使用了哪些标准条款、实验结论或案例 evidence_id
2. 机理层：这些参数和动作为什么会影响线宽、电阻、铺展、桥连、断线、结合力、层间匹配
3. 工程权衡层：为什么选择当前方案而不是更快/更厚/更高分辨率的方案，代价是什么

要求：
- 必须点名 evidence_id
- 必须指出 uncertainty_points 和 missing_information 对结论的影响
- 输出是自然语言，不要 JSON
- 输出适合直接写入论文方法或工程报告
"""

# 4. JSON 辅助函数
# =========================================================

def clean_json_text(text: str) -> str:
    """尽量清理模型返回的包裹内容。"""
    text = text.strip()

    # 去掉 markdown code fence
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # 如果前后有多余文本，尝试截取最外层 JSON 对象
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text.strip()


def invoke_json_model(system_prompt: str, user_prompt: str, schema_cls: Type[T]) -> T:
    """调用 DeepSeek JSON 输出，并转换成 Pydantic。"""
    response = json_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])

    raw = response.content if isinstance(response.content, str) else str(response.content)
    raw = clean_json_text(raw)

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"模型没有返回合法 JSON。\n原始输出：\n{raw}") from e

    try:
        return schema_cls(**data)
    except ValidationError as e:
        raise ValueError(
            f"JSON 能解析，但不符合 {schema_cls.__name__} 结构。\n数据：\n{json.dumps(data, ensure_ascii=False, indent=2)}"
        ) from e

# 5. 载入 Machine Profile
# =========================================================

def load_machine_profile() -> Dict:
    if not MACHINE_PROFILE_PATH.exists():
        raise FileNotFoundError(f"找不到 {MACHINE_PROFILE_PATH}")
    with open(MACHINE_PROFILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

# 6. 向量库
# =========================================================

def get_embeddings() -> DashScopeEmbeddings:
    return DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
    )


def load_pdf_documents(folder: Path, source_db: str) -> List[Document]:
    docs: List[Document] = []

    if not folder.exists():
        raise FileNotFoundError(f"目录不存在: {folder}")

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"{folder} 中没有 PDF 文件")

    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page_doc in pages:
            page_doc.metadata["source_db"] = source_db
            page_doc.metadata["source_name"] = pdf_path.name
            docs.append(page_doc)

    return docs


def build_vectorstore(
    source_db: str,
    pdf_dir: Path,
    persist_dir: Path,
    collection_name: str,
) -> Chroma:
    if FORCE_REINDEX and persist_dir.exists():
        shutil.rmtree(persist_dir)

    embeddings = get_embeddings()

    if persist_dir.exists():
        return Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
        )

    raw_docs = load_pdf_documents(pdf_dir, source_db=source_db)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = splitter.split_documents(raw_docs)

    for i, doc in enumerate(chunks):
        page = doc.metadata.get("page", None)
        doc.metadata["evidence_id"] = f"{source_db}:{doc.metadata.get('source_name', 'unknown')}:{i}"
        doc.metadata["page_num"] = page

    persist_dir.mkdir(parents=True, exist_ok=True)

    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    store.add_documents(chunks)
    return store


@lru_cache(maxsize=2)
def get_standards_store() -> Chroma:
    return build_vectorstore(
        source_db="standards",
        pdf_dir=STANDARDS_DIR,
        persist_dir=STANDARDS_DB_DIR,
        collection_name="standards_collection",
    )


@lru_cache(maxsize=2)
def get_experiments_store() -> Chroma:
    return build_vectorstore(
        source_db="experiments",
        pdf_dir=EXPERIMENTS_DIR,
        persist_dir=EXPERIMENTS_DB_DIR,
        collection_name="experiments_collection",
    )


def doc_to_evidence(doc: Document, source_db: str) -> EvidenceItem:
    snippet = doc.page_content.strip().replace("\n", " ")
    if len(snippet) > 450:
        snippet = snippet[:450] + "..."
    page_num = doc.metadata.get("page_num", doc.metadata.get("page", None))

    return EvidenceItem(
        evidence_id=doc.metadata.get("evidence_id", "unknown"),
        source_name=doc.metadata.get("source_name", "unknown"),
        source_db=source_db,
        page=page_num,
        snippet=snippet,
    )


def format_evidence_context(title: str, docs: List[Document], source_db: str) -> str:
    lines = [f"### {title}"]
    for doc in docs:
        ev = doc_to_evidence(doc, source_db=source_db)
        lines.append(
            json.dumps(
                ev.model_dump(),
                ensure_ascii=False
            )
        )
    return "\n".join(lines)


def build_retrieval_query(feature: FeatureState) -> str:
    parts = [
        f"process={feature.process}",
        f"material={feature.material}",
        f"substrate={feature.substrate}",
        f"geometry_type={feature.geometry_type}",
        f"is_curved_surface={feature.is_curved_surface}",
        f"is_multilayer={feature.is_multilayer}",
        f"has_vertical_interconnect={feature.has_vertical_interconnect}",
    ]
    if feature.target_linewidth_um is not None:
        parts.append(f"target_linewidth_um={feature.target_linewidth_um}")
    if feature.target_spacing_um is not None:
        parts.append(f"target_spacing_um={feature.target_spacing_um}")
    if feature.target_thickness_um is not None:
        parts.append(f"target_thickness_um={feature.target_thickness_um}")
    if feature.target_resistance_ohm is not None:
        parts.append(f"target_resistance_ohm={feature.target_resistance_ohm}")
    if feature.target_sheet_res_ohm_sq is not None:
        parts.append(f"target_sheet_res_ohm_sq={feature.target_sheet_res_ohm_sq}")

    parts.extend(feature.region_semantics)
    parts.extend(feature.risk_hints)
    return "; ".join([p for p in parts if p and p != "None"])

# 7. LangGraph Nodes
# =========================================================

def feature_node(state: AppState) -> AppState:
    user_query = state["user_query"]
    machine_profile = state["machine_profile"]

    user_prompt = f"""
请从下面任务中抽取 FeatureState，并返回 JSON。

任务描述：
{user_query}

MachineProfile:
{json.dumps(machine_profile, ensure_ascii=False, indent=2)}
"""

    feature_state = invoke_json_model(
        system_prompt=FEATURE_SYSTEM,
        user_prompt=user_prompt,
        schema_cls=FeatureState,
    )
    return {"feature_state": feature_state}


def param_node(state: AppState) -> AppState:
    feature_state = state["feature_state"]
    machine_profile = state["machine_profile"]

    standards_store = get_standards_store()
    experiments_store = get_experiments_store()

    query = build_retrieval_query(feature_state)

    standard_docs = standards_store.similarity_search(query, k=6)
    experiment_docs = experiments_store.similarity_search(query, k=6)

    standards_context = format_evidence_context(
        title="standards_context",
        docs=standard_docs,
        source_db="standards",
    )
    experiments_context = format_evidence_context(
        title="experiments_context",
        docs=experiment_docs,
        source_db="experiments",
    )

    user_prompt = f"""
请基于以下内容生成 ParamState，并返回 JSON。

FeatureState:
{feature_state.model_dump_json(indent=2)}

MachineProfile:
{json.dumps(machine_profile, ensure_ascii=False, indent=2)}

{standards_context}

{experiments_context}
"""

    param_state = invoke_json_model(
        system_prompt=PARAM_SYSTEM,
        user_prompt=user_prompt,
        schema_cls=ParamState,
    )

    # 如果模型漏掉 evidence，则自动兜底补上
    if not param_state.evidence:
        merged: List[EvidenceItem] = []
        for d in standard_docs:
            merged.append(doc_to_evidence(d, "standards"))
        for d in experiment_docs:
            merged.append(doc_to_evidence(d, "experiments"))
        param_state.evidence = merged

    return {"param_state": param_state}


def planner_node(state: AppState) -> AppState:
    feature_state = state["feature_state"]
    param_state = state["param_state"]
    machine_profile = state["machine_profile"]

    tool_capability_summary = {
        "surface_projection": True,
        "surface_slice": True,
        "curve_offset_fill": True,
        "linear_fill": True,
        "spiral_fill": True,
        "via_sequence_planning": True,
        "gcode_export": True,
        "note": "Replace with your real geometry/path-planning functions later."
    }

    user_prompt = f"""
请基于以下内容生成 PlanState，并返回 JSON。

FeatureState:
{feature_state.model_dump_json(indent=2)}

ParamState:
{param_state.model_dump_json(indent=2)}

MachineProfile:
{json.dumps(machine_profile, ensure_ascii=False, indent=2)}

ToolCapability:
{json.dumps(tool_capability_summary, ensure_ascii=False, indent=2)}
"""

    plan_state = invoke_json_model(
        system_prompt=PLANNER_SYSTEM,
        user_prompt=user_prompt,
        schema_cls=PlanState,
    )

    return {"plan_state": plan_state}


def explain_node(state: AppState) -> AppState:
    feature_state = state["feature_state"]
    param_state = state["param_state"]
    plan_state = state["plan_state"]

    user_prompt = f"""
FeatureState:
{feature_state.model_dump_json(indent=2)}

ParamState:
{param_state.model_dump_json(indent=2)}

PlanState:
{plan_state.model_dump_json(indent=2)}

请输出解释报告。
"""

    response = text_llm.invoke([
        SystemMessage(content=EXPLAIN_SYSTEM),
        HumanMessage(content=user_prompt),
    ])
    explanation = response.content if isinstance(response.content, str) else str(response.content)

    final_output = FinalOutput(
        feature_state=feature_state,
        param_state=param_state,
        plan_state=plan_state,
        explanation=explanation,
    )

    return {
        "explanation": explanation,
        "final_output": final_output,
    }

# 8. 构图
# =========================================================

def build_graph():
    graph = StateGraph(AppState)

    graph.add_node("feature_node", feature_node)
    graph.add_node("param_node", param_node)
    graph.add_node("planner_node", planner_node)
    graph.add_node("explain_node", explain_node)

    graph.add_edge(START, "feature_node")
    graph.add_edge("feature_node", "param_node")
    graph.add_edge("param_node", "planner_node")
    graph.add_edge("planner_node", "explain_node")
    graph.add_edge("explain_node", END)

    return graph.compile()

# 9. Main
# =========================================================

def main():
    machine_profile = load_machine_profile()

    user_query = """
我想在 PI 曲面基材上进行压电喷墨打印纳米银导线，并包含多层介电层覆盖与垂直互连。
目标线宽约 80 um，最小间距约 100 um，希望先得到一版可执行的初始参数方案、
工艺动作链和路径规划策略，并输出可解释依据。
"""

    graph = build_graph()
    result = graph.invoke(
        {
            "user_query": user_query,
            "machine_profile": machine_profile,
        }
    )

    final_output: FinalOutput = result["final_output"]

    print("=" * 80)
    print("FINAL OUTPUT")
    print("=" * 80)
    print(final_output.model_dump_json(indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()




