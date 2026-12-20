# Writing an atlas page

The atlas documents the architecture of OEH, a runtime governance kernel: the Rust workspace under `crates/` and the boundary SDK. `index.html` is a concentric map (the invariants at the centre, the governance core around them, the seams where algorithms and bodies attach) and each segment opens one page. The atlas is about architecture only: no tutorials, no evaluation or benchmark material, and nothing about packages built on top of the kernel. Every page is a plain HTML file in this folder that links `atlas.css` and `atlas.js`. There is no build step for pages. `tools/build_index.py` regenerates `index.html` from its page registry and marks a page as written when its file exists.

Read `overview.html` before writing: it is the model for structure, tone and components.

## What a page is for

One page explains one part of the system to someone who has not read the code: what it is, why it is there, how it works, and where to look. A reader should leave able to find the right file and predict what it does.

## Ground rules

1. **Write from the code in this repository, not from memory or from older documents.** Open the files. Every factual statement (a name, a default value, an order of steps, a count) must be something you saw in a file that exists here. If two sources disagree, the code wins.
2. **Name files, types and functions, not line numbers.** Lines drift. Write `crates/oeh-admission/src/verdict.rs` and `Verdict::rank`, not `verdict.rs:34`.
3. **If you could not confirm something, leave it out.** Do not hedge in the text. Keep a list of what you left out and report it when you hand the page over.
4. **Describe what is here.** No roadmap, no history of how it got this way, no comparison with other projects unless the code itself makes one.
5. **Nothing internal.** No machine names, addresses, account or login names, session ids, people's names, internal plan or ticket numbers, cloud-provider instance ids, or paths outside this repository.
6. **English first, plain and direct.** Short sentences, active voice, one idea each. Define a term the first time it appears. No em-dash asides, no "not X but Y", no rhetorical questions, no filler such as "it is worth noting". A page reads cold: do not assume the reader saw another page, link to it instead.
7. **No benchmarks, no applications.** OEH sits above a robot's low-level bus and below the algorithm that decides what to do. Do not describe a benchmark, a leaderboard, or any package that uses the kernel. A robot or device name appears only where a file is specific to it.

## Skeleton

Copy the head, the top bar, the frame and the script tag from `overview.html`. Then:

- `<body data-layer="...">` is one of `core` (the invariants), `control` (governance) or `seams`. It colours the page.
- The top bar's crumb names the layer: `/ <b>Governance</b>` or `/ <b>Seams</b>`.
- `<title>` is the page's `<h1>`. Add `<meta name="claude:search" content="...">` right after it: two to four plain sentences on what the page covers.
- Open with `<span class="eyebrow">Layer name</span>`, the `<h1>`, one `<p class="lede">` that says what this part is and why it exists, and a `<div class="src">` row naming the files or directories the page was written from.
- Then five to nine `<h2>` sections. The section rail is built from them, so keep headings short and concrete.
- End with `<h2>Related pages</h2>`, a `<div class="related">` of three to six links, and the `<p class="foot">` line from `overview.html`.

## Components (all in `atlas.css`)

| Use | Markup |
|---|---|
| Table | `<div class="tablewrap"><table>…</table></div>`; `<td class="num">` for right-aligned numbers |
| Ordered flow | `<ol class="steps"><li><div><strong>Name.</strong> text</div></li>…</ol>` |
| Cards | `<div class="cards">` (or `cards two`) of `<div class="card"><h3>…</h3><p>…</p></div>` |
| Callout | `<div class="callout"><p><strong>Label.</strong> text</p></div>`; add class `inv` for an invariant |
| Verdicts | `<span class="v v-allow">Allow</span>`, `v-ask`, `v-deny` |
| Inline token | `<code>…</code>`; a standalone tag: `<span class="chip">…</span>` |
| Code block | `<pre><code>…</code></pre>`, escaped; real code or commands from this repository only |
| Figure | `<figure><svg …>…</svg><figcaption>…</figcaption></figure>` |
| Related link | `<a class="k" href="kernel.html"><b>Title</b><span>One line.</span></a>`; class by target layer: `o` core, `c` governance, `s` seams |

Link to other atlas pages by file name. The page ids are: `overview`, `invariants`, `admission`, `rules`, `world-log`, `brains`, `protocol`, `adapters`, `kernel`.

## Figures

A page has one or two figures, each drawn because it shows a mechanism that prose would make the reader assemble: a path a proposal takes, a state machine, which process calls which. If a sentence says it faster, write the sentence.

- Hand-written inline `<svg>` with `viewBox`, `role="img"` and an `aria-label` that states what the picture shows. No script, no `<style>` and no external image inside it.
- Strokes, arrowheads and text in `currentColor`. Use a layer colour only where it carries meaning, through an inline style such as `style="stroke:var(--l-control);fill:var(--surface)"`. Never a literal hex colour: the page has a light and a dark theme.
- Text 11 to 13 px at drawn scale, short labels, aligned to a grid. Label every arrow with what moves along it.
- Check that no label overlaps a line or another label, and that nothing is clipped at the edge of the `viewBox`.

## Two editions and two themes

Every page exists twice: `name.html` in English and `name.zh.html` in Chinese. The English page is the source; the Chinese page is a translation of it with the same structure. `tools/build_index.py` writes both `index.html` and `index.zh.html`. Change the English page first, then carry the change into the Chinese one.

Each page links to its other edition in the head (`<link rel="alternate" hreflang=...>`) and in the top bar (`<a class="lang" ...>`). `atlas-theme.js` in the head applies a saved light or dark choice before the page paints; `atlas.js` adds the switch to the top bar. Pages follow the system setting until the reader chooses.

### What a Chinese page changes

- `<html lang="zh-CN">`; `<title>`, the `claude:search` meta and every visible sentence are in Chinese.
- The head's alternate link becomes `<link rel="alternate" hreflang="en" href="name.html">`.
- Top bar: `href="index.zh.html"` on the mark and on the map link, the crumb in Chinese (`从这里开始`, `不变式`, `治理`, `接缝`), the language link `<a class="lang" href="name.html" lang="en" hreflang="en">English</a>`, and `回到地图` as the map link text. The mark keeps the words `OEH Atlas`.
- Every link to an atlas page points at the Chinese file: `rules.html#clamp` becomes `rules.zh.html#clamp`.
- The foot line: `OpenEmbodied Harness Atlas。本图谱依据本仓库的源码写成；页面与代码不一致时，以代码为准。`

### What stays exactly as in the English page

- The element structure: the same sections, paragraphs, lists, tables, rows, cards and figures, in the same order. Do not add, merge or drop content.
- Every `id`, `class`, `data-*` attribute, `href` fragment and SVG geometry attribute.
- Everything inside `<code>` and `<pre>`: identifiers, paths, commands, event kinds, values, comments.
- Verdict chips keep their code names: `Allow`, `Ask`, `Deny`.
- Proper names: OpenEmbodied Harness, OEH, Rust, Python, JSON-RPC, Unix, WebSocket, SDK, crate names.

### Style

- Write the way a Chinese engineer writes documentation: natural word order, short sentences, one idea each. Translate the meaning, not the words.
- Put a half-width space between Chinese and Latin letters or digits (`每 200 ms 复查一次`). Use full-width punctuation in Chinese sentences.
- No dash asides (`——`), no rhetorical questions.
- In a figure, translate the labels and the `aria-label`; leave text with `class="mono"` and any identifier alone. A Chinese character is about as wide as the font size in pixels. If a label no longer fits its box or collides with a neighbour, shorten the wording first; move the text's `x` or `y` only if that is not enough.

### Terms

Use these, and only these, for the terms below. Give the English in brackets at a term's first use on a page when it is also a name in the code, for example `脑（brain）`.

| English | Chinese |
|---|---|
| runtime governance kernel | 运行时治理内核 |
| low-level bus | 底层总线 |
| body (of a robot) | 本体 |
| brain | 脑 |
| adapter | 适配器 |
| seam | 接缝 |
| governance | 治理 |
| invariant | 不变式 |
| admission | 准入 |
| proposal, to propose | 提案，提议 |
| verdict | 判定 |
| rule, rule chain | 规则，规则链 |
| to tighten, to loosen (a verdict) | 收紧，放宽 |
| tampering | 篡改 |
| to refuse, refusal | 拒绝 |
| approval, approver | 审批，审批方 |
| recheck | 复查 |
| capability | 能力 |
| vocabulary | 词汇表 |
| executor, execution | 执行器，执行 |
| motion, motion slot | 运动，运动槽 |
| lease, heartbeat | 租约，心跳 |
| to preempt, to revoke, to cancel | 抢占，撤销，取消 |
| emergency stop | 急停 |
| world log | 世界日志 |
| event, frame, stream | 事件，帧，流 |
| distiller, distilled state | 提炼器，提炼状态 |
| state machine | 状态机 |
| snapshot | 快照 |
| observation | 观测 |
| cursor, wake policy | 游标，唤醒策略 |
| salience | 显著度 |
| turn, turn handle | 回合，回合句柄 |
| to steer, to interrupt | 引导，打断 |
| plugin, fiber, manifest | 插件，纤程，清单 |
| effect (of a plugin) | 效果 |
| profile, bundle, patch | 配置档，配置包，补丁 |
| operation queue, backpressure | 操作队列，背压 |
| boundary protocol, transport | 边界协议，传输 |
| method, request, notification | 方法，请求，通知 |
| predictor | 预测器 |
| skill, memory note, ledger | 技能，记忆笔记，账本 |
| model provider | 模型提供方 |
| reference brain, native loop | 参考脑，原生循环 |

## Before handing a page over

- Every `href` to an atlas page uses an id from the list above.
- The file parses: every non-void element is closed, attributes are double-quoted, `&`, `<` and `>` in text and code are escaped.
- No statement rests on a file that does not exist in this repository.
- Run `python3 docs/atlas/tools/build_index.py` so the map picks the page up.
- The Chinese edition of the page carries the same change.
