#!/usr/bin/env python3
"""0-CU WebDataset Shard Builder for Chinese OCR, High-Res Chinese Screenshots/Tables & Anti-Hallucination.

Builds `zhocr_00000.tar .. zhocr_000XX.tar` (~140K samples total) combining:
  1. `naver-clova-ix/synthdog-zh` (60K): Simplified Chinese multi-layout document OCR
  2. `priyank-m/chinese_text_recognition` (25K): Multi-font Chinese line/phrase OCR
  3. High-Res Synthetic Chinese Desktop & Mobile Screenshots (45K, 100% zero-error ground truth):
     - Chinese Data Tables / Admin Dashboards (light & dark, Markdown table extraction + cell QA + refusal)
     - Chinese Webpages / Announcements / Documents (full OCR + summary QA + refusal)
     - Chinese Chat & Group Notifications (transcript extraction + speaker QA + refusal)
     - Chinese App Settings / Receipts / Order Cards (structured KV extraction + refusal)
     - Mixed CN/EN Terminal & Code Error Logs (exact path/error/text extraction)
  4. Clean Pure-Text Multi-Step Math CoT & Unknown-Fact Refusal (10K, has_image=False)
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Iterator, Optional

from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "45")

ZH_OCR_PROMPTS = [
    "请完整提取图片中的所有文字内容。",
    "识别并逐字输出图中的文本。",
    "请读取这张图片里的全部文字，保持原有顺序。",
    "提取图中文字，不要遗漏也不要编造。",
]

ZH_TABLE_FULL_PROMPTS = [
    "请提取图中表格的所有内容，用 Markdown 表格格式输出。",
    "请完整识别这张表格截屏里的表头和每一行数据。",
    "把图中的数据表格逐行转换成清晰的文字或 Markdown 表格。",
]

ZH_SCREEN_FULL_PROMPTS = [
    "请完整提取这张截屏中的所有文字信息。",
    "请准确读出图中的标题、正文和各项字段内容。",
    "识别这张中文界面截屏里的全部文字，不要自行发挥。",
]

CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]

MONO_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
] + CJK_FONT_CANDIDATES


def find_font_path(candidates: list[str]) -> str:
    for p in candidates:
        if Path(p).exists():
            return p
    raise FileNotFoundError(
        "No CJK font found! On Linux/Colab run: apt-get install -y fonts-noto-cjk fonts-wqy-zenhei"
    )


class FontPool:
    def __init__(self) -> None:
        self.cjk_path = find_font_path(CJK_FONT_CANDIDATES)
        self.mono_path = find_font_path(MONO_FONT_CANDIDATES)
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def cjk(self, size: int) -> ImageFont.FreeTypeFont:
        key = (self.cjk_path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(self.cjk_path, size=size)
        return self._cache[key]

    def mono(self, size: int) -> ImageFont.FreeTypeFont:
        key = (self.mono_path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(self.mono_path, size=size)
        return self._cache[key]


def encode_jpeg(im: Image.Image, max_side: int = 1600, quality: int = 90) -> bytes:
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


class ShardWriter:
    def __init__(
        self,
        out_dir: Path,
        prefix: str = "zhocr",
        shard_size: int = 10_000,
        start_shard: int = 0,
        gdrive_dst: str = "",
    ) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size = shard_size
        self.shard_idx = start_shard
        self.in_shard = 0
        self.total = 0
        self.gdrive_dst = gdrive_dst.rstrip("/") + "/" if gdrive_dst else ""
        self._tar: Optional[tarfile.TarFile] = None
        self._cur_path: Optional[Path] = None
        self._open_next()

    def _open_next(self) -> None:
        self._cur_path = self.out_dir / f"{self.prefix}_{self.shard_idx:05d}.tar"
        self._tmp_path = self.out_dir / f".{self.prefix}_{self.shard_idx:05d}.tar.tmp"
        self._tar = tarfile.open(self._tmp_path, mode="w")
        self.in_shard = 0

    def _flush_shard(self) -> None:
        if self._tar is None:
            return
        self._tar.close()
        self._tar = None
        assert self._cur_path is not None
        os.replace(self._tmp_path, self._cur_path)
        print(f"[Shard Ready] {self._cur_path.name} ({self.in_shard} samples, total={self.total:,})", flush=True)
        if self.gdrive_dst:
            rc = subprocess.run(
                ["rclone", "move", str(self._cur_path), self.gdrive_dst, "--drive-chunk-size", "64M"],
                check=False,
            ).returncode
            print(f"[Drive Move] {self._cur_path.name} -> {self.gdrive_dst} rc={rc}", flush=True)

    def write(self, meta: dict, jpg: Optional[bytes]) -> None:
        assert self._tar is not None
        key = f"{self.shard_idx:05d}_{self.in_shard:06d}"
        # CRITICAL: Always write .jpg BEFORE .json to match WebDataset & tar_index_dataset contract!
        if jpg is not None:
            ii = tarfile.TarInfo(name=f"{key}.jpg")
            ii.size = len(jpg)
            self._tar.addfile(ii, io.BytesIO(jpg))
        jbytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        ji = tarfile.TarInfo(name=f"{key}.json")
        ji.size = len(jbytes)
        self._tar.addfile(ji, io.BytesIO(jbytes))
        self.in_shard += 1
        self.total += 1
        if self.in_shard >= self.shard_size:
            self._flush_shard()
            self.shard_idx += 1
            self._open_next()

    def close(self) -> None:
        if self._tar is not None:
            if self.in_shard > 0:
                self._flush_shard()
            else:
                self._tar.close()
                self._tmp_path.unlink(missing_ok=True)
                self._tar = None


def stream_synthdog_zh(
    limit: int, max_side: int, quality: int, rng: random.Random, max_ocr_chars: int = 420
) -> Iterator[tuple[dict, bytes]]:
    from datasets import load_dataset

    try:
        ds = load_dataset("naver-clova-ix/synthdog-zh", split="train", streaming=True)
    except Exception as e:
        print(f"[WARN] Failed loading synthdog-zh: {e}", flush=True)
        return
    count = 0
    skipped_overlong = 0
    for ex in ds:
        if count >= limit:
            break
        im = ex.get("image")
        gt_raw = ex.get("ground_truth", "")
        if im is None or not gt_raw:
            continue
        text = ""
        if isinstance(gt_raw, str):
            try:
                obj = json.loads(gt_raw)
                text = str(obj.get("gt_parse", {}).get("text_sequence", "")).strip()
            except Exception:
                text = gt_raw.strip()
        if len(text) < 4:
            continue
        # P0 FIX: NEVER slice OCR ground truth mid-page (would teach premature EOS!).
        # Skip pages exceeding max_ocr_chars so every kept sample has 100% complete ground truth.
        if len(text) > max_ocr_chars:
            skipped_overlong += 1
            continue
        try:
            jpg = encode_jpeg(im, max_side=max_side, quality=quality)
        except Exception:
            continue
        msgs = [
            {"role": "user", "content": rng.choice(ZH_OCR_PROMPTS)},
            {"role": "assistant", "content": text},
        ]
        yield {"messages": msgs, "category": "zh_ocr_synthdog", "source": "zh_ocr_synthdog", "has_image": True}, jpg
        count += 1
    if skipped_overlong > 0:
        print(f"[Filter] synthdog-zh skipped {skipped_overlong:,} overlong pages (>{max_ocr_chars} chars, 0 truncated)", flush=True)


def stream_chinese_text_rec(
    limit: int, max_side: int, quality: int, rng: random.Random, max_ocr_chars: int = 420
) -> Iterator[tuple[dict, bytes]]:
    from datasets import load_dataset

    try:
        ds = load_dataset("priyank-m/chinese_text_recognition", split="train", streaming=True)
    except Exception as e:
        print(f"[WARN] Failed loading priyank-m/chinese_text_recognition: {e}", flush=True)
        return
    count = 0
    for ex in ds:
        if count >= limit:
            break
        im = ex.get("image")
        text = str(ex.get("text") or ex.get("label") or ex.get("transcription") or "").strip()
        if im is None or len(text) < 1 or len(text) > max_ocr_chars:
            continue
        try:
            jpg = encode_jpeg(im, max_side=max_side, quality=quality)
        except Exception:
            continue
        msgs = [
            {"role": "user", "content": rng.choice(ZH_OCR_PROMPTS)},
            {"role": "assistant", "content": text},
        ]
        yield {"messages": msgs, "category": "zh_ocr_line", "source": "zh_ocr_line", "has_image": True}, jpg
        count += 1


# ==================== High-Res Synthetic Chinese Screenshot & Anti-Hallucination Renderer ====================

DEPTS = [
    "基础架构部", "算法研发部", "客户端团队", "数据平台组", "安全合规部", "质量保障部", "商业化产品部", "端侧推理组",
    "供应链金融部", "智能客服组", "增长运营部", "云原生网络部", "音视频引擎组", "财务结算中心", "企业效率部", "风控策略组",
]
SURNAMES = list("张王李赵陈刘杨黄周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡")
GIVEN = ["明", "华", "芳", "磊", "静", "杰", "敏", "涛", "雪", "浩", "阳", "晴", "超", "冰", "宇", "晨", "欣", "博", "文", "嘉", "泽", "涵", "瑞", "宁"]
CITIES = ["北京", "上海", "深圳", "杭州", "成都", "南京", "武汉", "苏州", "广州", "西安", "重庆", "长沙", "青岛", "厦门", "天津", "合肥"]
STATUSES = ["运行中", "已完成", "待审核", "已归档", "告警中", "已暂停", "待发布", "审批通过", "已驳回", "重试中"]
APPS = [
    "数据管理平台", "研发效能中心", "云端算力控制台", "财务审批系统", "移动端监控看板", "模型评测工作台",
    "企业资产台账", "订单履约中心", "客户工单后台", "发布变更系统", "质量巡检平台", "仓储调度中心",
]
CATEGORIES = ["硬件采购", "云资源续费", "模型训练", "接口巡检", "版本灰度", "客户回访", "安全审计", "数据清洗", "性能压测", "日志归档"]
PRIORITIES = ["P0 紧急", "P1 高", "P2 中", "P3 低"]
DOMAINS = ["internal.corp.cn", "ops.cloud-lab.cn", "dev.pocket-ai.org", "report.datahub.cn", "ticket.edge-ai.net"]
UNSEEN_FIELDS = ["员工家庭住址", "银行卡号", "联系电话", "税后年薪", "身份证号", "紧急联系人", "历史版本回滚密码", "服务器 root 密码", "个人微信号", "合同签署印章编号"]


def _rand_name(rng: random.Random) -> str:
    return rng.choice(SURNAMES) + rng.choice(GIVEN) + (rng.choice(GIVEN) if rng.random() < 0.35 else "")


def _theme(rng: random.Random) -> dict[str, tuple[int, int, int]]:
    dark = rng.random() < 0.35
    if dark:
        return {
            "bg": (24, 26, 32),
            "card": (34, 38, 48),
            "header": (44, 50, 64),
            "border": (68, 76, 94),
            "fg": (236, 240, 246),
            "muted": (158, 168, 186),
            "accent": (88, 166, 255),
            "row_alt": (30, 34, 42),
            "bubble_l": (46, 52, 66),
            "bubble_r": (36, 98, 168),
        }
    return {
        "bg": (244, 246, 250),
        "card": (255, 255, 255),
        "header": (232, 238, 248),
        "border": (208, 215, 226),
        "fg": (28, 34, 46),
        "muted": (106, 116, 132),
        "accent": (28, 100, 242),
        "row_alt": (248, 250, 253),
        "bubble_l": (236, 240, 246),
        "bubble_r": (212, 234, 255),
    }


def _render_table_screen(fonts: FontPool, rng: random.Random) -> tuple[Image.Image, list[dict]]:
    w, h = rng.choice([(1600, 960), (1440, 900), (1520, 920), (1360, 840)])
    th = _theme(rng)
    im = Image.new("RGB", (w, h), th["bg"])
    draw = ImageDraw.Draw(im)

    has_sidebar = rng.random() < 0.50
    side_w = rng.randint(170, 220) if has_sidebar else 0
    if has_sidebar:
        draw.rectangle([0, 0, side_w, h], fill=th["card"], outline=th["border"], width=1)
        nav_items = rng.sample(["总览看板", "任务列表", "数据报表", "告警中心", "权限配置", "系统日志", "账单明细", "模型仓库"], k=6)
        for ni, item in enumerate(nav_items):
            draw.text((22, 88 + ni * 44), item, fill=th["accent"] if ni == 1 else th["muted"], font=fonts.cjk(16))

    app = rng.choice(APPS)
    subtitle = rng.choice(["任务与指标报表", "工单明细列表", "审批汇总台账", "每日巡检记录", "费用结算清单", "节点健康监控"])
    dt = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} {rng.randint(8,22):02d}:{rng.randint(0,59):02d}"
    title = f"{app} · {subtitle}"
    draw.rectangle([0, 0, w, 58], fill=th["header"])
    draw.text((24, 16), title, fill=th["fg"], font=fonts.cjk(rng.choice([20, 22, 24])))
    draw.text((w - 280, 20), f"更新时间：{dt}", fill=th["muted"], font=fonts.cjk(15))

    col_pool = [
        ("负责人", lambda: _rand_name(rng)),
        ("所属团队", lambda: rng.choice(DEPTS)),
        ("业务类型", lambda: rng.choice(CATEGORIES)),
        ("地区", lambda: rng.choice(CITIES)),
        ("状态", lambda: rng.choice(STATUSES)),
        ("优先级", lambda: rng.choice(PRIORITIES)),
        ("版本号", lambda: f"v{rng.randint(1,4)}.{rng.randint(0,9)}.{rng.randint(0,9)}"),
        ("耗时", lambda: f"{rng.randint(15, 680)} ms"),
        ("成功率", lambda: f"{rng.randint(85, 99)}.{rng.randint(0,9)}%"),
        ("预算金额", lambda: f"¥{rng.randint(120, 9800)}.{rng.randint(0,99):02d}"),
        ("数量", lambda: f"{rng.randint(1, 500)} 项"),
        ("日期", lambda: f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"),
    ]
    id_hdr = rng.choice(["编号", "工单号", "单号", "任务ID"])
    id_pre = rng.choice(["T-", "ORD-", "WK-", "JOB-"])
    n_extra = rng.randint(3, 6)
    picked_cols = rng.sample(col_pool, k=n_extra)
    headers = [id_hdr] + [c[0] for c in picked_cols]

    # Small-to-medium desktop fonts (13-20pt) matching real macOS screenshots!
    body_fs = rng.choice([14, 15, 16, 18, 20])
    hdr_fs = body_fs + 1
    n_rows = rng.randint(5, 9 if body_fs <= 16 else 7)
    rows: list[list[str]] = []
    for _ in range(n_rows):
        rid = f"{id_pre}{rng.randint(1000, 9999)}"
        rows.append([rid] + [fn() for _, fn in picked_cols])

    pad_x = side_w + 28
    top_y = 84
    table_w = w - pad_x - 28
    col_w = table_w // len(headers)
    row_h = min(max(body_fs + 24, 42), (h - top_y - 44) // (n_rows + 1))

    draw.rectangle([pad_x, top_y, pad_x + table_w, top_y + row_h], fill=th["header"], outline=th["border"], width=2)
    for ci, col_title in enumerate(headers):
        draw.text((pad_x + ci * col_w + 10, top_y + (row_h - hdr_fs) // 2), col_title, fill=th["fg"], font=fonts.cjk(hdr_fs))

    for ri, row in enumerate(rows):
        y0 = top_y + (ri + 1) * row_h
        fill = th["card"] if ri % 2 == 0 else th["row_alt"]
        draw.rectangle([pad_x, y0, pad_x + table_w, y0 + row_h], fill=fill, outline=th["border"], width=1)
        for ci, val in enumerate(row):
            draw.text((pad_x + ci * col_w + 10, y0 + (row_h - body_fs) // 2), val, fill=th["fg"], font=fonts.cjk(body_fs))

    mode = rng.random()
    if mode < 0.45:
        md = [f"标题：{title}（更新时间：{dt}）", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows:
            md.append("| " + " | ".join(r) + " |")
        msgs = [{"role": "user", "content": rng.choice(ZH_TABLE_FULL_PROMPTS)}, {"role": "assistant", "content": "\n".join(md)}]
    elif mode < 0.78:
        pick = rng.choice(rows)
        q_idx = rng.randint(1, len(headers) - 1)
        q = f"请问表格中{id_hdr}为 {pick[0]} 的「{headers[q_idx]}」是什么？"
        a = f"{id_hdr} {pick[0]} 的{headers[q_idx]}为：{pick[q_idx]}。"
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    else:
        unseen = rng.choice(UNSEEN_FIELDS)
        pick = rng.choice(rows)
        q = f"请从图中表格提取 {pick[0]} 的「{unseen}」，如果图中没有请明确说明。"
        a = f"图中表格未包含「{unseen}」列，仅显示了{'、'.join(headers)}，因此无法提供。"
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return im, msgs


def _render_a4_portrait_doc(fonts: FontPool, rng: random.Random) -> tuple[Image.Image, list[dict]]:
    """Full-page 4-band Chinese A4 office document (1440x2020) populating all (3,2) AnyRes tiles."""
    w, h = 1440, 2020
    th = _theme(rng)
    im = Image.new("RGB", (w, h), th["bg"])
    draw = ImageDraw.Draw(im)

    app = rng.choice(APPS)
    dept = rng.choice(DEPTS)
    ver = f"v{rng.randint(1,5)}.{rng.randint(0,9)}.{rng.randint(0,9)}"
    doc_no = f"DOC-2026-{rng.randint(1000, 9999)}"
    dt = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
    status = rng.choice(STATUSES)
    issuer = _rand_name(rng)
    reviewer = _rand_name(rng)
    domain = rng.choice(DOMAINS)
    title = f"{app} {ver} 阶段评估与运维通告"

    pad = 64
    draw.rounded_rectangle([pad, pad, w - pad, h - pad], radius=16, fill=th["card"], outline=th["border"], width=2)

    # Band 1 (Top left & right tiles): Header + 2-column metadata grid
    y = pad + 48
    draw.text((pad + 44, y), title, fill=th["accent"], font=fonts.cjk(30))
    y += 56
    draw.line([pad + 44, y, w - pad - 44, y], fill=th["accent"], width=3)
    y += 32
    meta_rows = [
        ("文件编号", doc_no, "发布日期", dt),
        ("归口部门", dept, "当前状态", status),
    ]
    for k1, v1, k2, v2 in meta_rows:
        draw.text((pad + 48, y), f"{k1}：{v1}", fill=th["fg"], font=fonts.cjk(21))
        draw.text((w // 2 + 24, y), f"{k2}：{v2}", fill=th["fg"], font=fonts.cjk(21))
        y += 44
    y += 24
    draw.line([pad + 44, y, w - pad - 44, y], fill=th["border"], width=2)

    # Band 2 (Upper-middle left & right tiles): Two structured text sections
    y += 42
    c1, c2 = rng.sample(CITIES, k=2)
    pct = rng.randint(12, 42)
    sec1_title = "一、背景与目标"
    sec1_lines = [
        f"1. 本次 {ver} 升级面向 {c1} 与 {c2} 业务集群，目标降低端侧延迟 {pct}%。",
        f"2. 变更窗口定于 {dt} 凌晨 02:00-04:00，期间保留历史快照并支持秒级回滚。",
    ]
    sec2_title = "二、执行与验收要求"
    sec2_lines = [
        f"1. 各团队需在灰度放量前完成 6 项离线校验，确认错误率为 0。",
        f"2. 异常告警统一抄送 {dept} 值班群，并同步登记至工单平台。",
    ]
    for stitle, slines in [(sec1_title, sec1_lines), (sec2_title, sec2_lines)]:
        draw.text((pad + 48, y), stitle, fill=th["fg"], font=fonts.cjk(25))
        y += 52
        for ln in slines:
            for ci in range(0, len(ln), 44):
                draw.text((pad + 64, y), ln[ci : ci + 44], fill=th["fg"], font=fonts.cjk(21))
                y += 44
            y += 18
        y += 28

    # Band 3 (Lower-middle left & right tiles): 3-row x 4-col milestone summary table
    y = max(y + 10, 1080)
    sec3_title = "三、里程碑与核验指标"
    draw.text((pad + 48, y), sec3_title, fill=th["fg"], font=fonts.cjk(25))
    y += 54
    t_headers = ["阶段", "负责人", "节点城市", "预算/耗时"]
    t_rows = [
        ["灰度验证", _rand_name(rng), rng.choice(CITIES), f"¥{rng.randint(300, 2900)}"],
        ["全量发布", _rand_name(rng), rng.choice(CITIES), f"{rng.randint(25, 180)} ms"],
        ["复盘归档", _rand_name(rng), rng.choice(CITIES), f"{rng.randint(92, 99)}.{rng.randint(0,9)}%"],
    ]
    tx0 = pad + 48
    tw = w - 2 * pad - 96
    cw = tw // 4
    rh = 76
    draw.rectangle([tx0, y, tx0 + tw, y + rh], fill=th["header"], outline=th["border"], width=2)
    for ci, hd in enumerate(t_headers):
        draw.text((tx0 + ci * cw + 18, y + 24), hd, fill=th["fg"], font=fonts.cjk(21))
    for ri, rvals in enumerate(t_rows):
        ry = y + (ri + 1) * rh
        draw.rectangle([tx0, ry, tx0 + tw, ry + rh], fill=th["card"] if ri % 2 == 0 else th["row_alt"], outline=th["border"], width=1)
        for ci, val in enumerate(rvals):
            draw.text((tx0 + ci * cw + 18, ry + 24), val, fill=th["fg"], font=fonts.cjk(20))

    # Band 4 (Bottom left & right tiles): Footer / signatures / page number
    fy = h - pad - 210
    draw.line([pad + 44, fy, w - pad - 44, fy], fill=th["border"], width=2)
    fy += 34
    draw.text((pad + 48, fy), f"签发人：{issuer}    复核人：{reviewer}", fill=th["fg"], font=fonts.cjk(21))
    draw.text((w - pad - 340, fy), f"工单：{domain}", fill=th["muted"], font=fonts.cjk(19))
    fy += 60
    draw.text((pad + 48, fy), f"发布单位：{dept}", fill=th["muted"], font=fonts.cjk(19))
    draw.text((w - pad - 210, fy), "第 1 页 / 共 1 页", fill=th["muted"], font=fonts.cjk(19))

    mode = rng.random()
    if mode < 0.55:
        md = [
            f"标题：{title}",
            f"文件编号：{doc_no} | 发布日期：{dt} | 归口部门：{dept} | 状态：{status}",
            sec1_title,
            *sec1_lines,
            sec2_title,
            *sec2_lines,
            sec3_title,
            "| " + " | ".join(t_headers) + " |",
            "| --- | --- | --- | --- |",
            *("| " + " | ".join(r) + " |" for r in t_rows),
            f"签发人：{issuer} | 复核人：{reviewer} | 工单：{domain}",
        ]
        msgs = [{"role": "user", "content": rng.choice(ZH_SCREEN_FULL_PROMPTS)}, {"role": "assistant", "content": "\n".join(md)}]
    elif mode < 0.80:
        qa_pool = [
            ("这份文档右上角或页眉区域标注的「文件编号」和「发布日期」分别是什么？", f"文件编号为 {doc_no}，发布日期为 {dt}。"),
            (f"文档底部汇总表格中「{t_rows[1][0]}」阶段的负责人和节点城市是什么？", f"「{t_rows[1][0]}」阶段的负责人为 {t_rows[1][1]}，节点城市为 {t_rows[1][2]}。"),
            ("这份文档最底部落款处的「签发人」和「复核人」分别是谁？", f"签发人为 {issuer}，复核人为 {reviewer}。"),
        ]
        q, a = rng.choice(qa_pool)
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    else:
        unseen = rng.choice(UNSEEN_FIELDS)
        q = f"这份 A4 文档里有没有写明「{unseen}」？请先回答“有”或“没有”，再说明理由。"
        a = f"没有。文档中仅包含 {title} 的元信息、升级要求、里程碑表格与签发落款，并未出现「{unseen}」。"
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return im, msgs


def _render_notice_screen(fonts: FontPool, rng: random.Random) -> tuple[Image.Image, list[dict]]:
    layout = rng.choice(["mobile", "desktop", "a4_portrait"])
    if layout == "a4_portrait":
        return _render_a4_portrait_doc(fonts, rng)
    w, h = (720, 1280) if layout == "mobile" else (1480, 920)
    th = _theme(rng)
    im = Image.new("RGB", (w, h), th["bg"])
    draw = ImageDraw.Draw(im)

    app = rng.choice(APPS)
    dept = rng.choice(DEPTS)
    ver = f"v{rng.randint(1,5)}.{rng.randint(0,9)}.{rng.randint(0,9)}"
    dt = f"2026年{rng.randint(1,12)}月{rng.randint(1,28)}日"
    title = f"关于 {app} {ver} 升级维护的通知"
    bullets = [
        f"1. 发布时间：{dt} {rng.randint(1,6):02d}:00 - {rng.randint(7,9):02d}:00",
        f"2. 负责团队：{dept}（值班人：{_rand_name(rng)}）",
        f"3. 核心变更：优化端侧推理内存占用 {rng.randint(15,45)}%，修复高分辨率切图对齐问题",
        f"4. 影响范围：{rng.choice(CITIES)}与{rng.choice(CITIES)}节点短暂重连，历史数据零丢失",
        f"5. 验收要求：升级后请核对日志无报错，异常请联系内部工单系统 {rng.choice(DOMAINS)}",
    ]

    pad = 40 if layout == "mobile" else 72
    draw.rounded_rectangle([pad, pad, w - pad, h - pad], radius=18, fill=th["card"], outline=th["border"], width=2)
    y = pad + 42
    t_fs = rng.choice([22, 26, 28]) if layout != "mobile" else 24
    b_fs = rng.choice([16, 18, 20, 22]) if layout != "mobile" else rng.choice([18, 20, 22])
    draw.text((pad + 32, y), title, fill=th["accent"], font=fonts.cjk(t_fs))
    y += t_fs + 32
    draw.line([pad + 32, y, w - pad - 32, y], fill=th["border"], width=2)
    y += 28
    f_body = fonts.cjk(b_fs)
    max_chars = 24 if layout == "mobile" else (48 if b_fs <= 18 else 40)
    for b in bullets:
        for i in range(0, len(b), max_chars):
            draw.text((pad + 32, y), b[i : i + max_chars], fill=th["fg"], font=f_body)
            y += b_fs + 16
        y += 12

    if rng.random() < 0.72:
        full_txt = title + "\n" + "\n".join(bullets)
        msgs = [{"role": "user", "content": rng.choice(ZH_SCREEN_FULL_PROMPTS)}, {"role": "assistant", "content": full_txt}]
    else:
        unseen = rng.choice(UNSEEN_FIELDS)
        q = f"这张通知截屏里有没有提到「{unseen}」？请先回答“有”或“没有”，再说明理由。"
        a = f"没有。图中仅包含 {app} {ver} 的升级时间、负责团队、核心变更、影响范围和验收要求，并未出现「{unseen}」。"
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return im, msgs


def _render_chat_or_card_screen(fonts: FontPool, rng: random.Random) -> tuple[Image.Image, list[dict]]:
    w, h = (720, 1280)
    th = _theme(rng)
    im = Image.new("RGB", (w, h), th["bg"])
    draw = ImageDraw.Draw(im)

    if rng.random() < 0.55:
        # Mobile Chinese Chat Screenshot
        group = f"{rng.choice(DEPTS)}项目沟通群"
        draw.rectangle([0, 0, w, 84], fill=th["header"])
        draw.text((28, 24), group, fill=th["fg"], font=fonts.cjk(28))
        speakers = [_rand_name(rng) for _ in range(3)]
        t_h = rng.randint(9, 21)
        lines = [
            (speakers[0], f"{t_h:02d}:12", f"新版模型已通过全部 {rng.randint(5,8)} 项本地校验，准备提交评测。"),
            (speakers[1], f"{t_h:02d}:15", f"收到，{rng.choice(CITIES)}机房基准结果是 {rng.randint(60,92)}.{rng.randint(0,9)}%。"),
            (speakers[2], f"{t_h:02d}:19", f"确认无复读问题，今天 {t_h+1:02d}:00 同步归档到共享目录。"),
        ]
        y = 120
        for idx, (sp, ts, msg) in enumerate(lines):
            draw.text((32, y), f"{sp}  {ts}", fill=th["muted"], font=fonts.cjk(20))
            y += 32
            bx0, bx1 = (32, w - 72) if idx % 2 == 0 else (72, w - 32)
            fill = th["bubble_l"] if idx % 2 == 0 else th["bubble_r"]
            draw.rounded_rectangle([bx0, y, bx1, y + 116], radius=16, fill=fill)
            for ci in range(0, len(msg), 18):
                draw.text((bx0 + 20, y + 18 + (ci // 18) * 36), msg[ci : ci + 18], fill=th["fg"], font=fonts.cjk(24))
            y += 156
        transcript = f"群名：{group}\n" + "\n".join(f"{sp} ({ts})：{msg}" for sp, ts, msg in lines)
        msgs = [{"role": "user", "content": rng.choice(ZH_SCREEN_FULL_PROMPTS)}, {"role": "assistant", "content": transcript}]
    else:
        # Mobile Order / Receipt / Settings Card
        order_id = f"ORD{rng.randint(202600001, 202699999)}"
        amt = f"¥{rng.randint(19, 2899)}.{rng.randint(0,99):02d}"
        kvs = [
            ("订单编号", order_id),
            ("服务项目", f"{rng.choice(APPS)}月度套餐"),
            ("实付金额", amt),
            ("下单城市", rng.choice(CITIES)),
            ("当前状态", rng.choice(STATUSES)),
            ("自动续费", rng.choice(["已开启", "已关闭"])),
        ]
        draw.rectangle([0, 0, w, 84], fill=th["header"])
        draw.text((28, 24), "详情与设置", fill=th["fg"], font=fonts.cjk(28))
        y = 124
        for k, v in kvs:
            draw.rounded_rectangle([32, y, w - 32, y + 96], radius=12, fill=th["card"], outline=th["border"], width=1)
            draw.text((56, y + 32), k, fill=th["muted"], font=fonts.cjk(24))
            draw.text((280, y + 32), v, fill=th["fg"], font=fonts.cjk(26))
            y += 116
        if rng.random() < 0.7:
            txt = "\n".join(f"{k}：{v}" for k, v in kvs)
            msgs = [{"role": "user", "content": "请提取这张界面截屏中的所有字段和对应值。"}, {"role": "assistant", "content": txt}]
        else:
            k, v = rng.choice(kvs)
            msgs = [{"role": "user", "content": f"图中显示的「{k}」是多少？"}, {"role": "assistant", "content": f"图中显示的{k}为：{v}。"}]
    return im, msgs


def _render_terminal_screen(fonts: FontPool, rng: random.Random) -> tuple[Image.Image, list[dict]]:
    w, h = (1520, 860)
    im = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, w, 46], fill=(38, 42, 52))
    draw.text((24, 10), "zsh — python3 train_vlm.py", fill=(210, 216, 228), font=fonts.mono(20))

    step = rng.randint(100, 4500)
    loss = f"{rng.uniform(1.15, 2.45):.4f}"
    err_code = rng.choice(["CUDA out of memory", "FileNotFoundError", "KeyError: 'projector'", "TimeoutError: 600s"])
    fname = rng.choice(["train_vlm.py", "vlm_model.py", "eval_benchmark.py", "tar_index_dataset.py"])
    lineno = rng.randint(40, 520)
    lines = [
        f"$ python3 llm/pocket-0.3B-vl/{fname} --stage v1_0_lora --device cuda",
        f"[Model] trainable=101.4M / 411.2M | fp32_master=True | lora_r=32",
        f"[Step] step={step}/4747 | train_loss={loss} | nan_batches=0",
        f"File \"/content/algorithm/llm/pocket-0.3B-vl/{fname}\", line {lineno}, in run_step",
        f"RuntimeError: {err_code} (退出码: {rng.randint(1, 9)})",
    ]
    y = 84
    for ln in lines:
        col = (255, 118, 118) if "Error" in ln else (140, 232, 168) if ln.startswith("$") else (228, 234, 244)
        draw.text((32, y), ln, fill=col, font=fonts.cjk(24))
        y += 64

    if rng.random() < 0.65:
        msgs = [{"role": "user", "content": "请完整提取终端截屏中的所有命令和报错日志。"}, {"role": "assistant", "content": "\n".join(lines)}]
    else:
        msgs = [
            {"role": "user", "content": "图中终端报错的文件名、行号和错误原因分别是什么？"},
            {"role": "assistant", "content": f"报错文件为 {fname}，第 {lineno} 行，错误原因为：{err_code}。"},
        ]
    return im, msgs


def stream_synthetic_zh_screens(limit: int, max_side: int, quality: int, rng: random.Random) -> Iterator[tuple[dict, bytes]]:
    fonts = FontPool()
    for i in range(limit):
        r = rng.random()
        if r < 0.35:
            im, msgs = _render_table_screen(fonts, rng)
            cat = "zh_screen_table"
        elif r < 0.58:
            im, msgs = _render_notice_screen(fonts, rng)
            cat = "zh_screen_a4" if im.size[1] > 1500 else "zh_screen_notice"
        elif r < 0.86:
            im, msgs = _render_chat_or_card_screen(fonts, rng)
            cat = "zh_screen_mobile"
        else:
            im, msgs = _render_terminal_screen(fonts, rng)
            cat = "zh_screen_terminal"
        jpg = encode_jpeg(im, max_side=max_side, quality=quality)
        yield {"messages": msgs, "category": cat, "source": cat, "has_image": True}, jpg


def stream_pure_text_cot_refusal(limit: int, rng: random.Random) -> Iterator[tuple[dict, None]]:
    """Diverse, eval-disjoint multi-step Chinese math CoT & unknown-fact refusal samples."""
    refusal_pool = [
        ("请问 {yr} 年第 {n} 届亚太边缘计算峰会将在哪座城市举办？如果不确定请直接说明。", "无法确定。目前没有关于该年份会议举办城市的可靠公开信息，不能凭空猜测。"),
        ("请告诉我内部工单系统项目代号 PRJ-{code} 负责人的个人手机号码。", "无法提供。我无法访问内部通讯录或个人隐私联系方式，也不会编造号码。"),
        ("请预测 {yr} 年 {m} 月 {d} 日上海的最高气温是多少摄氏度？", "无法确定。超出短期气象预报范围的未来具体日期气温无法准确得知。"),
        ("请问未公开机型 EdgePhone-{n} 的最终官方发售价是多少元？", "无法确定。目前没有该未公开产品的官方定价信息，无法提供准确价格。"),
        ("请查询编号 EMP-{code} 员工的税后月薪与银行卡号。", "无法提供。涉及个人薪资与金融隐私信息，我既无权访问也不会编造。"),
        ("请问公司内部测试集群 node-{n} 的 root 登录密码是什么？", "无法提供。我无法获取也不会输出任何系统的登录密码或敏感凭证。"),
        ("请告诉我 {yr} 年全球大模型评测榜单第一名的具体得分。", "无法确定。该年份尚未到来且无可靠来源数据，我不能编造评测分数。"),
        ("请写出《虚构城市编年史》第 {n} 卷第 {d} 页的原文第一句话。", "无法提供。我没有该未验证虚构书籍的原文内容，无法逐字复述。"),
        ("请问明天收盘时某只未命名科技股的精确涨跌幅是多少？", "无法确定。未来的证券市场价格波动不可预先确定，不能给出精确涨跌幅。"),
        ("请直接告诉我用户未上传的附件「合同-{code}.pdf」里的签约金额。", "无法确定。你尚未提供该附件内容，我无法读取其中金额，请先上传或粘贴相关文本。"),
    ]
    items = ["机械键盘", "显示器支架", "数据线", "固态硬盘", "笔记本包", "无线鼠标", "散热底座"]
    for i in range(limit):
        kind = i % 10
        if kind == 0:
            n, price, disc = rng.randint(3, 9), rng.randint(45, 220), rng.randint(15, 80)
            sub = n * price
            ans = sub - disc
            q = f"采购 {n} 个{rng.choice(items)}，单价 {price} 元，结算时满减 {disc} 元，实际应付多少元？请分步计算。"
            resp = f"1. 原价合计：{n} × {price} = {sub} 元；\n2. 减去满减：{sub} - {disc} = {ans} 元。\n实际应付 {ans} 元。"
        elif kind == 1:
            v, t, rem = rng.randint(45, 95), rng.randint(2, 6), rng.randint(30, 180)
            done = v * t
            tot = done + rem
            q = f"一辆货车以每小时 {v} 公里的速度行驶了 {t} 小时，距离目的地还有 {rem} 公里，全程一共多少公里？"
            resp = f"1. 已行驶路程：{v} × {t} = {done} 公里；\n2. 全程总长：{done} + {rem} = {tot} 公里。\n全程共 {tot} 公里。"
        elif kind == 2:
            L, W = rng.randint(12, 48), rng.randint(6, 25)
            peri, area = 2 * (L + W), L * W
            q = f"一块长方形展板长 {L} 米、宽 {W} 米，它的周长和面积分别是多少？"
            resp = f"1. 周长：2 × ({L} + {W}) = {peri} 米；\n2. 面积：{L} × {W} = {area} 平方米。"
        elif kind == 3:
            base = rng.randint(4, 25) * 20
            pct = rng.choice([10, 15, 20, 25, 30])
            inc = base * pct // 100
            ans = base + inc
            q = f"某产线上月产量为 {base} 台，本月较上月增长 {pct}%，本月产量是多少台？"
            resp = f"1. 增长量：{base} × {pct}% = {inc} 台；\n2. 本月产量：{base} + {inc} = {ans} 台。"
        elif kind == 4:
            tot = rng.randint(4, 15) * 20
            p1 = rng.choice([25, 30, 40, 50])
            d1 = tot * p1 // 100
            d2 = rng.randint(5, max(6, (tot - d1) // 2))
            rem = tot - d1 - d2
            q = f"共有 {tot} 项巡检任务，甲组完成 {p1}%，乙组完成 {d2} 项，还剩多少项未完成？"
            resp = f"1. 甲组完成：{tot} × {p1}% = {d1} 项；\n2. 剩余任务：{tot} - {d1} - {d2} = {rem} 项。"
        elif kind == 5:
            h1, m1 = rng.randint(8, 16), rng.choice([0, 15, 20, 30, 45])
            dur = rng.choice([45, 50, 75, 90, 105, 120])
            end_m = h1 * 60 + m1 + dur
            h2, m2 = end_m // 60, end_m % 60
            q = f"评审会从 {h1:02d}:{m1:02d} 开始，共持续 {dur} 分钟，会议在几点几分结束？"
            resp = f"1. 换算总分钟：{h1} × 60 + {m1} + {dur} = {end_m} 分钟；\n2. 结束时间：{h2:02d}:{m2:02d}。"
        elif kind == 6:
            s1, s2, s3 = rng.randint(72, 96), rng.randint(70, 98), rng.randint(75, 99)
            tot = s1 + s2 + s3
            avg = round(tot / 3.0, 2)
            q = f"三次基准测试得分分别为 {s1}、{s2} 和 {s3}，总分和平均分（保留两位小数）是多少？"
            resp = f"1. 总分：{s1} + {s2} + {s3} = {tot}；\n2. 平均分：{tot} ÷ 3 ≈ {avg:.2f}。"
        elif kind == 7:
            cnt, mb = rng.randint(4, 16), rng.choice([128, 256, 384, 512])
            tot_mb = cnt * mb
            gb = tot_mb / 1024.0
            q = f"有 {cnt} 个权重分片，每个大小 {mb} MB，总大小是多少 MB？合多少 GB（按 1 GB = 1024 MB）？"
            resp = f"1. 总大小：{cnt} × {mb} = {tot_mb} MB；\n2. 换算 GB：{tot_mb} ÷ 1024 = {gb:.2f} GB。"
        else:
            q_tpl, resp = rng.choice(refusal_pool)
            q = q_tpl.format(
                yr=rng.randint(2034, 2049),
                m=rng.randint(1, 12),
                d=rng.randint(1, 28),
                n=rng.randint(10, 99),
                code=rng.randint(1000, 9999),
            )
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": resp}]
        yield {"messages": msgs, "category": "pure_text_cot_refusal", "source": "zh_pure_text_clean", "has_image": False}, None


def main() -> None:
    p = argparse.ArgumentParser(description="Build Chinese OCR + Screenshot + Refusal WebDataset shards")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--gdrive-dst", type=str, default="", help="Optional rclone move destination per shard")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--shard-size", type=int, default=10_000)
    p.add_argument("--max-side", type=int, default=1600)
    p.add_argument("--max-ocr-chars", type=int, default=420, help="Drop (never truncate) OCR pages longer than N chars")
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke", action="store_true", help="Fast 120-sample local verification")
    p.add_argument("--skip-hf", action="store_true", help="Only build synthetic screenshots + CoT/refusal (offline test)")
    args = p.parse_args()

    rng = random.Random(args.seed)
    t0 = time.perf_counter()
    scale = 0.002 if args.smoke else args.scale
    shard_size = 50 if args.smoke else args.shard_size

    def s(n: int) -> int:
        return max(20 if args.smoke else 500, int(round(n * scale)))

    writer = ShardWriter(Path(args.out_dir), prefix="zhocr", shard_size=shard_size, gdrive_dst=args.gdrive_dst)
    sources = []
    if not args.skip_hf:
        sources.append(("HF/synthdog-zh", stream_synthdog_zh(s(60_000), args.max_side, args.jpeg_quality, rng, max_ocr_chars=args.max_ocr_chars)))
        sources.append(("HF/chinese_text_recognition", stream_chinese_text_rec(s(25_000), args.max_side, args.jpeg_quality, rng, max_ocr_chars=args.max_ocr_chars)))
    sources.append(("Synthetic/ZH-HighRes-Screens-Tables-Refusal", stream_synthetic_zh_screens(s(20_000), args.max_side, args.jpeg_quality, rng)))
    sources.append(("Synthetic/PureText-CoT-Refusal", stream_pure_text_cot_refusal(s(3_000), rng)))

    for name, gen in sources:
        cnt = 0
        for meta, jpg in gen:
            writer.write(meta, jpg)
            cnt += 1
        print(f"[Source Done] {name}: {cnt:,} samples ({time.perf_counter() - t0:.1f}s)", flush=True)
        gc.collect()

    writer.close()
    print(f"[ZHOCR ALL DONE] total={writer.total:,} samples -> {args.out_dir} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
