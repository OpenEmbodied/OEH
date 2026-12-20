#!/usr/bin/env python3
"""Write the two maps of the OEH Atlas: docs/atlas/index.html (English) and index.zh.html (Chinese).

The page registry below is the single list of atlas pages, with the wording of both editions. A page whose
file does not exist yet is drawn dashed on the map and listed as in progress. Run from anywhere:

    python3 docs/atlas/tools/build_index.py
"""
import html
import math
from pathlib import Path

ATLAS = Path(__file__).resolve().parent.parent

# layer id -> css colour token, centre to rim
LAYERS = {"core": "var(--l-core)", "control": "var(--l-control)", "seams": "var(--l-seams)"}

# id, layer, chips (identifiers, the same in both editions)
PAGES = [
    ("invariants", "core", ["Allow < Ask < Deny", "act/refused", "safety/tamper_attempt"]),
    ("admission", "control", ["act/proposed", "act/admitted", "act/result", "lease"]),
    ("rules", "control", ["rule-whitelist", "rule-fsm", "rule-clamp", "rule-estop"]),
    ("world-log", "control", ["WorldLog", "StateRegistry", "Observation", "wake"]),
    ("brains", "seams", ["BrainSink", "TurnHandle", "brain-native"]),
    ("protocol", "seams", ["plugin/register", "turn/propose", "capability/execute", "oeh_sdk"]),
    ("adapters", "seams", ["CapabilitySpec", "Executor", "capability/heartbeat"]),
    ("kernel", "seams", ["Plugin", "Fiber", "oeh run", "profiles/"]),
]

# route name key -> page ids, in reading order
ROUTES = [("first", ["overview", "invariants", "admission", "world-log"]),
          ("algorithm", ["brains", "protocol", "rules"]),
          ("body", ["adapters", "protocol", "kernel"])]

# the public repository the pages are written from
CODE_URL = "https://github.com/OpenEmbodied/OEH"

# counted on the repository this atlas ships in
STATS = [("8", "crates"), ("16", "rules"), ("37", "methods"), ("797", "tests")]

EN = {
    "lang": "en", "suffix": "", "other_suffix": ".zh", "other_lang": "zh-CN", "other_name": "中文", "upright": False,
    "title": "OpenEmbodied Harness Atlas",
    "search": "Documentation map for OpenEmbodied Harness (OEH), an open-source runtime governance kernel for embodied agents, written in Rust. A concentric diagram shows the invariants at the centre, the governance core around them (admission, rules, world log) and the seams where algorithms and robot bodies attach; each segment opens an illustrated page. Also called the OEH docs or OEH architecture atlas. Available in English and Chinese, with light and dark themes.",
    "eyebrow": "OpenEmbodied Harness &middot; atlas",
    "lede": "OEH is a runtime governance kernel for embodied agents. It sits above a robot's low-level bus and below whatever algorithm decides what to do. The algorithm proposes. The kernel decides whether the motion runs, holds it on a lease while it does, and records every step in one log.",
    "stats": {"crates": "Rust crates", "rules": "admission rules", "methods": "boundary methods", "tests": "kernel tests"},
    "snapshot": "workspace version 0.1.2 &middot; Apache-2.0", "code": "Code: ",
    "progress": "{n} of {total} pages written &middot; ",
    "map_label": "Concentric map of OpenEmbodied Harness. The four invariants sit at the centre. The inner ring is the governance core: admission, rules and the world log. The outer ring holds the seams: brains at the top, where algorithms attach; adapters at the bottom, where the low-level bus attaches; the boundary protocol and kernel assembly at the sides.",
    "above": ("ALGORITHMS", "learned policies, language-model agents, planners"),
    "below": ("LOW-LEVEL BUS", "vendor control stacks, simulators, device drivers"),
    "lens_ey": "Start here", "lens_title": "Architecture overview",
    "lens_text": "The whole kernel on one page: where it sits, the path of one proposal, the single record, and the two seams.",
    "lens_go": "Open overview →", "lens_writing": "This page is being written.",
    "lens_hint": "Hover or focus a segment to preview its page here. The centre is what the kernel guarantees, the inner ring is how it governs, the outer ring is where things attach.",
    "routes_title": "Three ways through", "routes_sub": "Each route is a reading order for one kind of visitor.",
    "layers_title": "From the centre out", "layers_sub": "Every page, grouped by the layer it documents.",
    "endnote": "Pages are written from the source in this repository and name the files they describe. Where a page and the code disagree, the code is right; please open an issue.",
    "overview_word": "overview",
    "layers": {
        "core": ("Invariants", "What the kernel keeps true, whatever is plugged into it."),
        "control": ("Governance", "The core: decide whether a motion runs, bound it while it does, and record it."),
        "seams": ("Seams", "Where things attach: algorithms above, bodies below, and the plugin structure that holds them."),
    },
    "routes": {
        "first": ("First visit", "What the kernel is for, what it guarantees, how one proposed motion is admitted, and where the record of it lives."),
        "algorithm": ("Plug in an algorithm", "What a brain may do in a turn, how an external process attaches as one, and the rules its proposals will meet."),
        "body": ("Attach a body", "What an adapter declares and executes, the wire it speaks, and the profile row that switches it on."),
    },
    # id -> (map label, map sub-label, route word, title, summary, one-line summary)
    "pages": {
        "invariants": ("The four", "invariants", "invariants", "The four invariants",
                       "The properties the kernel is built to keep: a brain can only propose, rules can only tighten, unknown means no motion, and vendor differences stay inside adapters. Where each is enforced, and the tests that hold it.",
                       "The properties the kernel is built to keep: a brain can only propose, rules can only tighten, unknown means no motion, and vendor differences stay inside adapters."),
        "admission": ("Admission", "propose, admit, execute", "admission", "Admission and execution",
                      "The fixed pipeline every proposal walks: vocabulary, rule chain, approval, recheck, execution. A running motion holds a lease, is rechecked, and can be revoked; every step leaves an event.",
                      "The fixed pipeline every proposal walks: vocabulary, rule chain, approval, recheck, execution."),
        "rules": ("Rules", "sixteen, only ever tighter", "rules", "Rule catalogue",
                  "The sixteen shipped rules: what each one reads, when it asks or denies, and which bundles switch it on. Three of them may rewrite parameters; none may loosen a verdict.",
                  "The sixteen shipped rules: what each one reads, when it asks or denies, and which bundles switch it on."),
        "world-log": ("World log", "one clock, one record", "world log", "World log and observations",
                      "Frames, events and distilled state flow into one ordered log with one clock. Each brain has a cursor on it, and a wake policy decides which events open a turn.",
                      "Frames, events and distilled state flow into one ordered log with one clock."),
        "brains": ("Brains", "the algorithms above", "brains", "Brain contract and native loop",
                   "The upper seam. A brain is anything that answers a turn: a learned policy, a language-model agent, a planner. The contract, the turn handle, the reference loop that ships, and the guard on what a brain may change about itself.",
                   "The upper seam. A brain is anything that answers a turn: a learned policy, a language-model agent, a planner."),
        "protocol": ("Protocol", "the wire", "protocol", "Boundary protocol and SDK",
                     "A JSON-RPC line protocol over a Unix socket, WebSocket or stdio. Plugins, brains, approvers and observers each get a small set of methods, mirrored by the Python SDK.",
                     "A JSON-RPC line protocol over a Unix socket, WebSocket or stdio."),
        "adapters": ("Adapters", "the bus below", "adapters", "Adapters and capabilities",
                     "The lower seam. An adapter declares the streams it publishes and the capabilities it can execute, runs what the kernel admits, and heartbeats while it does. A dropped connection and a disposed plugin are the same event.",
                     "The lower seam. An adapter declares the streams it publishes and the capabilities it can execute, runs what the kernel admits, and heartbeats while it does."),
        "kernel": ("Assembly", "plugins and profiles", "assembly", "Kernel assembly",
                   "One Rust process. Plugins register at compile time, a profile decides which rows are active, and each becomes a fiber that activates when its dependencies do and undoes its effects when they go.",
                   "One Rust process."),
    },
}

ZH = {
    "lang": "zh-CN", "suffix": ".zh", "other_suffix": "", "other_lang": "en", "other_name": "English", "upright": True,
    "title": "OpenEmbodied Harness 图谱",
    "search": "OpenEmbodied Harness（OEH）的文档地图。OEH 是用 Rust 写的开源具身智能体运行时治理内核。同心圆图的圆心是不变式，内圈是治理核心（准入、规则、世界日志），外圈是算法和机器人本体接入的接缝；点开每一块是一页带图的说明。也叫 OEH 文档或 OEH 架构图谱。有中文和英文两版，支持深色和浅色主题。",
    "eyebrow": "OpenEmbodied Harness &middot; 图谱",
    "lede": "OEH 是面向具身智能体的运行时治理内核。它位于机器人底层总线之上、决定做什么的算法之下。算法提议；内核决定这个动作能不能执行，执行期间用租约约束它，并把每一步记进同一份日志。",
    "stats": {"crates": "个 Rust crate", "rules": "条准入规则", "methods": "个边界方法", "tests": "个内核测试"},
    "snapshot": "工作区版本 0.1.2 &middot; Apache-2.0", "code": "代码：",
    "progress": "已写完 {n} / {total} 页 &middot; ",
    "map_label": "OpenEmbodied Harness 的同心圆地图。圆心是四条不变式。内圈是治理核心：准入、规则和世界日志。外圈是接缝：上方是脑，算法从这里接入；下方是适配器，底层总线从这里接入；两侧是边界协议和内核装配。",
    "above": ("算法", "学习型策略、语言模型智能体、规划器"),
    "below": ("底层总线", "厂商控制栈、仿真器、设备驱动"),
    "lens_ey": "从这里开始", "lens_title": "架构总览",
    "lens_text": "一页看完整个内核：它在哪一层、一个提案走过的路、唯一的记录，以及上下两条接缝。",
    "lens_go": "打开总览 →", "lens_writing": "这一页还在写。",
    "lens_hint": "把鼠标移到或聚焦到某一块，这里会预览对应的页面。圆心是内核保证的事，内圈是它怎么治理，外圈是东西从哪里接入。",
    "routes_title": "三条阅读路线", "routes_sub": "每条路线是为一类读者排好的阅读顺序。",
    "layers_title": "从圆心向外", "layers_sub": "全部页面，按所在的层分组。",
    "endnote": "各页依据本仓库的源码写成，并写明所描述的文件。页面与代码不一致时，以代码为准；欢迎提 issue。",
    "overview_word": "总览",
    "layers": {
        "core": ("不变式", "不管接入什么，内核始终保持成立的事。"),
        "control": ("治理", "核心：决定一个动作能不能执行，执行时约束它，并把它记录下来。"),
        "seams": ("接缝", "接入的位置：上面接算法，下面接本体，以及把它们装在一起的插件结构。"),
    },
    "routes": {
        "first": ("第一次来", "内核是做什么的、保证什么、一个被提议的动作怎样通过准入，以及它的记录存在哪里。"),
        "algorithm": ("接入一个算法", "脑在一个回合里能做什么、外部进程怎样作为脑接入，以及它的提案会遇到哪些规则。"),
        "body": ("接入一个本体", "适配器声明什么、执行什么，它用什么协议通信，以及配置档里哪一行把它打开。"),
    },
    "pages": {
        "invariants": ("四条", "不变式", "不变式", "四条不变式",
                       "内核要保持成立的性质：脑只能提议，规则只能收紧，未知就不动，厂商差异留在适配器里。每一条在哪里强制执行，由哪些测试守住。",
                       "内核要保持成立的性质：脑只能提议，规则只能收紧，未知就不动，厂商差异留在适配器里。"),
        "admission": ("准入", "提议、准入、执行", "准入", "准入与执行",
                      "每个提案都要走的固定流水线：词汇表、规则链、审批、复查、执行。运行中的运动持有租约，会被复查，也可以被撤销；每一步都留下一条事件。",
                      "每个提案都要走的固定流水线：词汇表、规则链、审批、复查、执行。"),
        "rules": ("规则", "十六条，只会收紧", "规则", "规则目录",
                  "随仓库提供的十六条规则：每条读什么、什么时候 Ask 或 Deny、由哪些配置包打开。其中三条可以改写参数；没有一条可以放宽判定。",
                  "随仓库提供的十六条规则：每条读什么、什么时候 Ask 或 Deny、由哪些配置包打开。"),
        "world-log": ("世界日志", "一个时钟，一份记录", "世界日志", "世界日志与观测",
                      "帧、事件和提炼状态汇入同一份有序日志，只用一个时钟。每个脑在日志上有自己的游标，由唤醒策略决定哪些事件开启一个回合。",
                      "帧、事件和提炼状态汇入同一份有序日志，只用一个时钟。"),
        "brains": ("脑", "上方的算法", "脑", "脑的契约与原生循环",
                   "上方的接缝。凡是能应答一个回合的东西都是脑：学习型策略、语言模型智能体、规划器。本页讲契约、回合句柄、随仓库提供的参考循环，以及对脑能改动自身哪些内容的限制。",
                   "上方的接缝。凡是能应答一个回合的东西都是脑：学习型策略、语言模型智能体、规划器。"),
        "protocol": ("协议", "线上协议", "协议", "边界协议与 SDK",
                     "一个按行传输的 JSON-RPC 协议，可以走 Unix socket、WebSocket 或 stdio。插件、脑、审批方和观察者各有一小组方法，Python SDK 与之一一对应。",
                     "一个按行传输的 JSON-RPC 协议，可以走 Unix socket、WebSocket 或 stdio。"),
        "adapters": ("适配器", "下方的总线", "适配器", "适配器与能力",
                     "下方的接缝。适配器声明自己发布的流和能执行的能力，执行内核准入的提案，并在执行期间发送心跳。连接断开和插件被销毁，对内核是同一件事。",
                     "下方的接缝。适配器声明自己发布的流和能执行的能力，执行内核准入的提案，并在执行期间发送心跳。"),
        "kernel": ("装配", "插件与配置档", "装配", "内核装配",
                   "一个 Rust 进程。插件在编译期注册，配置档决定哪些行生效；每一行成为一个纤程，依赖就绪时激活，依赖消失时撤销自己的效果。",
                   "一个 Rust 进程。插件在编译期注册，配置档决定哪些行生效。"),
    },
}

CX, CY = 350.0, 372.0
CORE_R = 76
RINGS = [("control", 86, 196), ("seams", 206, 330)]
GAP = 6.0


def pt(r, deg):
    a = math.radians(deg)
    return CX + r * math.cos(a), CY + r * math.sin(a)


def sector(r0, r1, a0, a1):
    large = 1 if (a1 - a0) > 180 else 0
    x0, y0 = pt(r1, a0); x1, y1 = pt(r1, a1); x2, y2 = pt(r0, a1); x3, y3 = pt(r0, a0)
    return (f"M{x0:.2f} {y0:.2f}A{r1} {r1} 0 {large} 1 {x1:.2f} {y1:.2f}L{x2:.2f} {y2:.2f}"
            f"A{r0} {r0} 0 {large} 0 {x3:.2f} {y3:.2f}Z")


def label_arc(r, a0, a1, clockwise):
    large = 1 if (a1 - a0) > 180 else 0
    if clockwise:
        x0, y0 = pt(r, a0); x1, y1 = pt(r, a1)
        return f"M{x0:.2f} {y0:.2f}A{r} {r} 0 {large} 1 {x1:.2f} {y1:.2f}"
    x0, y0 = pt(r, a1); x1, y1 = pt(r, a0)
    return f"M{x0:.2f} {y0:.2f}A{r} {r} 0 {large} 0 {x1:.2f} {y1:.2f}"


def esc(s):
    return html.escape(s, quote=True)


def build(T):
    sfx = T["suffix"]
    P = T["pages"]
    ids = [p[0] for p in PAGES]
    ready = {pid for pid in ids if (ATLAS / f"{pid}{sfx}.html").is_file()}
    if (ATLAS / f"overview{sfx}.html").is_file():
        ready.add("overview")

    def attrs(pid, layer, chips):
        _label, _sub, _word, title, desc, _short = P[pid]
        href = f' href="{pid}{sfx}.html"' if pid in ready else ""
        cls = "seg" if pid in ready else "seg todo"
        todo = "" if pid in ready else ' tabindex="0" role="link" aria-disabled="true"'
        return (f'<a class="{cls}"{href} style="--c:{LAYERS[layer]}" data-layer="{esc(T["layers"][layer][0])}" '
                f'data-title="{esc(title)}" data-desc="{esc(desc)}" data-chips="{esc("|".join(chips))}" '
                f'aria-label="{esc(title)}: {esc(desc)}"{todo}>')

    svg = [f'<svg viewBox="0 0 700 764" role="img" aria-label="{esc(T["map_label"])}">', "<defs>"]
    body = []
    for layer, r0, r1 in RINGS:
        pages = [p for p in PAGES if p[1] == layer]
        n = len(pages)
        rm = (r0 + r1) / 2
        span = 360.0 / n
        gap = math.degrees(GAP / rm)
        start = -90.0 - span / 2
        for i, (pid, _layer, chips) in enumerate(pages):
            a0 = start + i * span + gap / 2
            a1 = start + (i + 1) * span - gap / 2
            mid = math.radians((a0 + a1) / 2)
            # text reads left to right along the top, and top to bottom at both sides
            clockwise = math.sin(mid) < -0.01 or math.cos(mid) > 0.99
            out, inn = (rm + 2, rm - 17) if clockwise else (rm - 9, rm + 12)
            if T["upright"] and abs(math.cos(mid)) > 0.3:
                # side segments: Chinese reads badly along a steep arc, so set it level at the segment's middle
                x, y = pt(rm - 6, (a0 + a1) / 2)
                body.append(attrs(pid, layer, chips) + f'<path class="s" d="{sector(r0, r1, a0, a1)}"/>'
                            f'<text class="t" x="{x:.1f}" y="{y - 3:.1f}" text-anchor="middle">{esc(P[pid][0])}</text>'
                            f'<text class="u" x="{x:.1f}" y="{y + 16:.1f}" text-anchor="middle">{esc(P[pid][1])}</text></a>')
                continue
            la, lb = f"l-{pid}", f"s-{pid}"
            svg.append(f'<path id="{la}" d="{label_arc(out, a0, a1, clockwise)}"/>')
            svg.append(f'<path id="{lb}" d="{label_arc(inn, a0, a1, clockwise)}"/>')
            body.append(attrs(pid, layer, chips) + f'<path class="s" d="{sector(r0, r1, a0, a1)}"/>'
                        f'<text class="t"><textPath href="#{la}" startOffset="50%" text-anchor="middle">{esc(P[pid][0])}</textPath></text>'
                        f'<text class="u"><textPath href="#{lb}" startOffset="50%" text-anchor="middle">{esc(P[pid][1])}</textPath></text></a>')
    svg.append("</defs>")
    core = PAGES[0]
    body.append(attrs(*core) + f'<circle class="s" cx="{CX}" cy="{CY}" r="{CORE_R}"/>'
                f'<text class="t" x="{CX}" y="{CY - 2}" text-anchor="middle">{esc(P[core[0]][0])}</text>'
                f'<text class="t" x="{CX}" y="{CY + 17}" text-anchor="middle">{esc(P[core[0]][1])}</text></a>')
    bottom = CY + RINGS[-1][2]
    body.append(f'<g class="outside"><text x="{CX}" y="14" text-anchor="middle">{esc(T["above"][0])}</text>'
                f'<text class="o2" x="{CX}" y="30" text-anchor="middle">{esc(T["above"][1])}</text>'
                f'<text x="{CX}" y="{bottom + 30:.0f}" text-anchor="middle">{esc(T["below"][0])}</text>'
                f'<text class="o2" x="{CX}" y="{bottom + 46:.0f}" text-anchor="middle">{esc(T["below"][1])}</text></g>')
    svg.extend(body)
    svg.append("</svg>")

    def link(pid):
        word = T["overview_word"] if pid == "overview" else P[pid][2]
        return f'<a href="{pid}{sfx}.html">{esc(word)}</a>' if pid in ready else esc(word)

    routes = "".join(
        f'<div class="route"><h3>{esc(T["routes"][key][0])}</h3><ol>{"".join(f"<li>{link(s)}</li>" for s in steps)}</ol>'
        f'<p>{esc(T["routes"][key][1])}</p></div>'
        for key, steps in ROUTES)

    layers = []
    for layer, colour in LAYERS.items():
        name, about = T["layers"][layer]
        items = []
        for pid, lyr, _chips in PAGES:
            if lyr != layer:
                continue
            inner = f"<b>{esc(P[pid][3])}</b><span>{esc(P[pid][5])}</span>"
            items.append(f'<li><a href="{pid}{sfx}.html">{inner}</a></li>' if pid in ready else f'<li><div class="soon">{inner}</div></li>')
        layers.append(f'<div class="layer" style="--c:{colour}"><h3>{esc(name)}</h3><p>{esc(about)}</p><ul>{"".join(items)}</ul></div>')

    stats = "".join(f"<li><b>{esc(v)}</b>{esc(T['stats'][k])}</li>" for v, k in STATS)
    n_ready = len(ready)
    total = len(PAGES) + 1
    progress = "" if n_ready == total else T["progress"].format(n=n_ready, total=total)
    overview_go = (f'<a class="go" href="overview{sfx}.html">{T["lens_go"]}</a>' if "overview" in ready
                   else f'<p class="hint">{T["lens_writing"]}</p>')
    osfx = T["other_suffix"]
    page = f"""<!DOCTYPE html>
<html lang="{T["lang"]}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(T["title"])}</title>
<meta name="claude:search" content="{esc(T["search"])}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=Source+Sans+3:ital,wght@0,400;0,500;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap">
<link rel="stylesheet" href="atlas.css">
<link rel="alternate" hreflang="{T["other_lang"]}" href="index{osfx}.html">
<script src="atlas-theme.js"></script>
</head>
<body>
<!-- Generated by tools/build_index.py from its page registry. Edit the registry, not this file. -->
<div class="bar top">
  <span class="spacer"></span>
  <a class="lang" href="index{osfx}.html" lang="{T["other_lang"]}" hreflang="{T["other_lang"]}">{T["other_name"]}</a>
</div>
<header class="hero">
  <span class="eyebrow">{T["eyebrow"]}</span>
  <h1>{esc(T["title"])}</h1>
  <p class="lede">{esc(T["lede"])}</p>
  <ul class="stats">{stats}</ul>
  <p class="snapshot">{progress}{T["snapshot"]} &middot; {T["code"]}<a href="{CODE_URL}">{CODE_URL.split("//")[1]}</a></p>
</header>
<div class="mapwrap">
  <div class="map">
    {"".join(svg)}
  </div>
  <aside class="lens" id="lens" aria-live="polite">
    <div class="ey">{esc(T["lens_ey"])}</div>
    <h2>{esc(T["lens_title"])}</h2>
    <p>{esc(T["lens_text"])}</p>
    {overview_go}
    <p class="hint">{esc(T["lens_hint"])}</p>
  </aside>
</div>
<section class="band">
  <h2>{esc(T["routes_title"])}</h2>
  <p class="sub">{esc(T["routes_sub"])}</p>
  <div class="routes">{routes}</div>
</section>
<section class="band">
  <h2>{esc(T["layers_title"])}</h2>
  <p class="sub">{esc(T["layers_sub"])}</p>
  <div class="layers">{"".join(layers)}</div>
</section>
<p class="endnote">{esc(T["endnote"])}</p>
<script src="atlas.js"></script>
</body>
</html>
"""
    name = f"index{sfx}.html"
    (ATLAS / name).write_text(page, encoding="utf-8")
    print(f"{name} written: {n_ready}/{total} pages ready")


def main():
    build(EN)
    build(ZH)


if __name__ == "__main__":
    main()
