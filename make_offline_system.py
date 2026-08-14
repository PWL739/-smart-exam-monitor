# -*- coding: utf-8 -*-
"""把 web_demo/ 打包成单个自包含 HTML：模型(onnx)、推理引擎(wasm)、ort.min.js
全部以 data-URI / 内联方式嵌入，双击（file://）即可在 Chrome 内真实运行检测，无需任何服务。
用法：python make_offline_system.py
产物：离线检测系统.html
"""
import base64
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "web_demo" / "index.html"
ASSETS = ROOT / "web_demo" / "assets"
OUT = ROOT / "离线检测系统.html"


def b64(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    html = SRC.read_text(encoding="utf-8")

    wasm_uri = "data:application/wasm;base64," + b64(ASSETS / "ort-wasm-simd.wasm")
    model_uri = "data:application/octet-stream;base64," + b64(ASSETS / "best.onnx")
    ort_js = (ASSETS / "ort.min.js").read_text(encoding="utf-8")
    # 防止内联脚本中出现 </script> 提前闭合
    ort_js = ort_js.replace("</script>", "<\\/script>")

    embed = (
        "<script>\n"
        "window.EMBEDDED_WASM=" + _js_str(wasm_uri) + ";\n"
        "window.EMBEDDED_MODEL=" + _js_str(model_uri) + ";\n"
        "</script>\n"
        "<script>\n" + ort_js + "\n</script>"
    )

    marker = '<script src="./assets/ort.min.js"></script>'
    if marker not in html:
        raise SystemExit("找不到 ort.min.js 引用标记，模板可能已改动。")
    html = html.replace(marker, embed)

    # 标题里标注离线自包含
    html = html.replace("离线版（浏览器内真实检测）", "离线自包含版（双击即用）")

    OUT.write_text(html, encoding="utf-8")
    mb = OUT.stat().st_size / 1024 / 1024
    print("已生成单文件离线系统:", OUT.name, f"({mb:.1f} MB)")
    print("双击即可在浏览器内运行，无需安装 Python、无需启动服务。")


def _js_str(s):
    # data-URI 只含安全字符，用双引号包裹即可
    return '"' + s + '"'


if __name__ == "__main__":
    main()
