# Build the Chinese version of the idea changelog from entries.json + translated chunks.
import json, re, html
from pathlib import Path
from datetime import datetime

SP = Path(r"C:\tmp\claude\d--OneDrive-Emory-OneDrive---Emory-Research-doc-larvae\0479dfe9-e809-4015-83ec-f5779c142287\scratchpad")
OUT = Path(r"d:\OneDrive_Emory\OneDrive - Emory\Research_doc\larvae\jello_restore\idea_changelog_zh.html")

dump = json.loads((SP / "entries.json").read_text(encoding="utf-8"))
zh = {}
for f in sorted((SP / "zh_chunks").glob("chunk_*.zh.json")):
    try:
        for it in json.loads(f.read_text(encoding="utf-8")):
            if it.get("id") and it.get("zh"):
                zh[it["id"]] = it["zh"]
    except Exception as ex:
        print(f"WARN bad chunk {f.name}: {ex}")

INLINE_CODE = re.compile(r"`([^`\n]{1,120})`")
BOLD = re.compile(r"\*\*([^*\n]{1,200})\*\*")
HEADING = re.compile(r"^(#{1,4})\s+(.*)$", re.M)


def md_lite(t):
    t = html.escape(t)
    t = HEADING.sub(lambda m: "<span class=hd>" + m.group(2) + "</span>", t)
    t = BOLD.sub(r"<b>\1</b>", t)
    t = INLINE_CODE.sub(r"<code>\1</code>", t)
    return t


def fmt_ts(iso):
    if not iso:
        return ""
    return datetime.fromisoformat(iso).strftime("%m-%d %H:%M")


def preview(t, n=110):
    s = re.sub(r"\s+", " ", t).strip()
    return s[:n] + ("…" if len(s) > n else "")


css = """
:root{--bg:#fafaf8;--fg:#1d1d1f;--mut:#71717a;--card:#fff;--ub:#0b6bcb;--ubg:#eef5fd;
 --ab:#e4e4e7;--abg:#fff;--code:#f4f4f5;--hd:#0b6bcb}
@media(prefers-color-scheme:dark){:root{--bg:#141416;--fg:#e6e6e9;--mut:#9b9ba3;
 --card:#1d1d21;--ub:#5aa2e8;--ubg:#182636;--ab:#2c2c31;--abg:#1a1a1e;--code:#26262b;--hd:#7cb8f2}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
 font:15px/1.7 -apple-system,'Segoe UI','Microsoft YaHei','PingFang SC',sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:24px;margin:8px 0 2px}.sub{color:var(--mut);font-size:13px;margin-bottom:18px}
.toolbar{position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:5;
 border-bottom:1px solid var(--ab);margin-bottom:14px}
.toolbar button{background:var(--card);color:var(--fg);border:1px solid var(--ab);
 border-radius:6px;padding:4px 12px;font-size:13px;cursor:pointer;margin-right:8px}
nav ol{margin:0 0 26px;padding-left:22px;font-size:14px}
nav a{color:var(--ub);text-decoration:none}nav a:hover{text-decoration:underline}
nav .d{color:var(--mut);font-size:12px;margin-left:6px}
h2{font-size:17px;margin:34px 0 12px;padding-top:10px;border-top:2px solid var(--ab)}
h2 .d{color:var(--mut);font-weight:400;font-size:13px;margin-left:8px}
.u{background:var(--ubg);border-left:3px solid var(--ub);border-radius:0 8px 8px 0;
 padding:10px 14px;margin:16px 0 8px}
.u .who{font-weight:600;color:var(--ub);font-size:12px;letter-spacing:.4px}
.cm{color:var(--mut);font-size:13px;margin:12px 0;padding-left:14px}
.cp{color:var(--mut);font-size:12px;margin:14px 0;text-align:center}
details.a{background:var(--abg);border:1px solid var(--ab);border-radius:8px;
 margin:8px 0 8px 18px;padding:0}
details.a summary{cursor:pointer;padding:8px 14px;color:var(--mut);font-size:13px;
 list-style:none;display:flex;gap:8px;align-items:baseline}
details.a summary::before{content:'\\25B8';color:var(--mut);font-size:11px;flex:none}
details.a[open] summary::before{content:'\\25BE'}
details.a summary .who{font-weight:600;color:var(--fg);flex:none}
details.a .body{padding:2px 16px 12px;border-top:1px dashed var(--ab)}
.ts{color:var(--mut);font-size:11px;float:right;margin-left:10px}
.txt{white-space:pre-wrap;word-wrap:break-word;font-size:14.5px}
.txt code{background:var(--code);border-radius:4px;padding:0 4px;font-size:13px}
.hd{font-weight:700;color:var(--hd)}
.imgs{margin-top:8px}
.imgs img{max-width:min(100%,560px);max-height:420px;border:1px solid var(--ab);
 border-radius:6px;margin:6px 8px 0 0;display:inline-block;vertical-align:top;cursor:zoom-in}
.imgs img.big{max-width:100%;max-height:none;cursor:zoom-out}
"""
js = """
function setAll(open){document.querySelectorAll('details.a').forEach(d=>d.open=open)}
document.addEventListener('click',e=>{if(e.target.matches('.imgs img'))e.target.classList.toggle('big')})
"""

n_user = sum(1 for s in dump for e in s["entries"] if e["kind"] == "user")
n_asst = sum(1 for s in dump for e in s["entries"] if e["kind"] == "assistant")
n_img = sum(len(e["images"]) for s in dump for e in s["entries"])
missing = 0

parts = []
parts.append("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>")
parts.append("<meta name='viewport' content='width=device-width,initial-scale=1'>")
parts.append("<title>果冻效应校正项目 - 对话记录（中文版）</title>")
parts.append("<style>" + css + "</style><script>" + js + "</script></head><body><div class='wrap'>")
parts.append("<h1>Larvae 工作区 &mdash; 对话记录（2026年7月7日起）</h1>")
gen = datetime.now().strftime("%Y-%m-%d %H:%M")
parts.append(f"<div class='sub'>自 2026-07-07 以来的全部对话（果冻效应校正 / PLUMB 及相关工作）&middot; "
             f"{len(dump)} 个会话 &middot; {n_user} 条用户消息 &middot; {n_asst} 条 Claude 回复 &middot; "
             f"{n_img} 张附图 &middot; 已省略代码、工具调用与生成产物 &middot; 已去除续接会话的重复消息 &middot; "
             f"由英文原文翻译 &middot; 生成于 {gen}</div>")
parts.append("<div class='toolbar'><button onclick='setAll(true)'>展开全部回复</button>"
             "<button onclick='setAll(false)'>收起全部回复</button></div>")


def text_of(e):
    global missing
    if e["kind"] in ("user", "assistant", "command", "note") and e["text"].strip():
        t = zh.get(e["id"])
        if t:
            return t
        missing += 1
    return e["text"]


parts.append("<nav><ol>")
for s in dump:
    first_user = next((text_of(e) for e in s["entries"] if e["kind"] == "user"), "")
    parts.append(f"<li><a href='#s{s['session']}'>{html.escape(preview(first_user, 70)) or s['sid']}</a>"
                 f"<span class='d'>{fmt_ts(s['ts'])}</span></li>")
parts.append("</ol></nav>")

for s in dump:
    entries = s["entries"]
    tss = [e["ts"] for e in entries if e["ts"]]
    rng = (fmt_ts(tss[0]) + " → " + fmt_ts(tss[-1])) if tss else ""
    parts.append(f"<h2 id='s{s['session']}'>会话 {s['session']}<span class='d'>{rng} &middot; {s['sid']}</span></h2>")
    for e in entries:
        kind, text = e["kind"], text_of(e)
        tshtml = f"<span class='ts'>{fmt_ts(e['ts'])}</span>" if e["ts"] else ""
        if kind == "user":
            imgs_html = ""
            if e["images"]:
                tags = "".join(f"<img src='{u}' loading='lazy'>" for u in e["images"])
                imgs_html = "<div class='imgs'>" + tags + "</div>"
            parts.append(f"<div class='u'>{tshtml}<div class='who'>用户</div>"
                         f"<div class='txt'>{md_lite(text)}</div>{imgs_html}</div>")
        elif kind == "command":
            parts.append(f"<div class='cm'>{tshtml}&#9998; {html.escape(text)}</div>")
        elif kind == "compact":
            parts.append("<div class='cp'>&#8943; 上下文已压缩，会话继续 &#8943;</div>")
        elif kind == "interrupt":
            parts.append("<div class='cp'>&#9209; 用户中断了本次回复</div>")
        elif kind == "note":
            parts.append(f"<div class='cp'>&#8942; {html.escape(text)} &#8942;</div>")
        else:
            parts.append(f"<details class='a'><summary><span class='who'>Claude</span> "
                         f"{html.escape(preview(text))}{tshtml}</summary>"
                         f"<div class='body'><div class='txt'>{md_lite(text)}</div></div></details>")

parts.append("</div></body></html>")
OUT.write_text("\n".join(parts), encoding="utf-8")
print(f"translations loaded={len(zh)} missing(fallback to English)={missing}")
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")
