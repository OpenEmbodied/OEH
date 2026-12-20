# OEH Atlas

The architecture documentation of OpenEmbodied Harness, as a set of static pages. OEH is a runtime governance kernel for embodied agents: it sits above a robot's low-level bus and below the algorithm that decides what to do.

- Read it online: <https://openembodied.github.io/> (中文: <https://openembodied.github.io/index.zh.html>)
- Read it from a checkout: open `index.html` (English) or `index.zh.html` (中文) in a browser. The pages are plain files: no server and no build.

Every page comes in English and Chinese, and in a light and a dark theme. The switches are in the top bar.

| Layer | Pages |
|---|---|
| Start here | `overview` |
| Invariants | `invariants` |
| Governance | `admission`, `rules`, `world-log` |
| Seams | `brains`, `protocol`, `adapters`, `kernel` |

## Changing it

- `AUTHORING.md` has the rules for writing a page, the two-edition rules and the Chinese term table.
- `python3 docs/atlas/tools/build_index.py` regenerates both maps from the page registry.
- `python3 docs/atlas/tools/check_pages.py` checks that every page parses, links only within its edition, and that each Chinese page matches its English source.
- The website is served from the repository `OpenEmbodied/openembodied.github.io`. To publish a change, copy the `.html`, `.css` and `.js` files of this folder to the root of that repository.

## 中文说明

这是 OpenEmbodied Harness 的架构文档，由一组静态页面组成。OEH 是面向具身智能体的运行时治理内核，位于机器人底层总线之上、决定做什么的算法之下。

在线阅读：<https://openembodied.github.io/index.zh.html>。本地阅读直接用浏览器打开 `index.zh.html`，不需要服务器，也不需要构建。每一页都有中文和英文两版，支持深色和浅色主题，在页面顶栏切换。
