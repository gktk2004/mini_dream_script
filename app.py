import os
import uuid
import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, send_from_directory

UPLOAD_FOLDER = "generated_html"
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB limit
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# ---------- Element Detection Without OCR ----------
def detect_elements_without_ocr(img):
    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    elements = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if area < 500 or w > width*0.9 or h > height*0.9:
            continue
        typ = "button" if w > h * 1.5 else "text"
        text = "Button" if typ == "button" else "Text"
        elements.append({"type": typ, "x": x, "y": y, "w": w, "h": h, "text": text})
    return elements, width, height

# ---------- Convert AST to HTML ----------
def ast_to_html(ast, img_width, img_height):
    html = f"<div style='position:relative; width:{img_width}px; height:{img_height}px; background-color:#f0f0f0; border:1px solid black; font-family:Arial, sans-serif;'>\n"
    css = """
    <style>
        .text-element { background-color: white; border: 1px solid #ccc; padding: 5px; font-size: 14px; color: #333; }
        .button-element { background-color: #007bff; color: white; border: none; padding: 10px; font-size: 14px; cursor: pointer; border-radius: 4px; }
        .button-element:hover { background-color: #0056b3; }
    </style>
    """
    html += css
    for e in ast:
        if e["type"] == "button":
            html += f"<button class='button-element' style='position:absolute; left:{e['x']}px; top:{e['y']}px; width:{e['w']}px; height:{e['h']}px;'>{e['text']}</button>\n"
        else:
            html += f"<div class='text-element' style='position:absolute; left:{e['x']}px; top:{e['y']}px; width:{e['w']}px; height:{e['h']}px;'>{e['text']}</div>\n"
    html += "</div>"
    return html

# ---------- Flask Routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("sketch")
        if not file or not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            return "No valid image file uploaded", 400

        data = file.read()
        if len(data) > MAX_FILE_SIZE:
            return "File too large (max 10MB)", 400

        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return "Unable to decode image or image is empty", 400

        ast, img_width, img_height = detect_elements_without_ocr(img)
        if not ast:
            return render_template("result.html",
                                   html_code="<p>No elements detected in the sketch. Try a clearer image.</p>",
                                   download_path=None,
                                   debug_img=None,
                                   raw_html="<p>No elements detected.</p>")

        html_out = ast_to_html(ast, img_width, img_height)

        uid = str(uuid.uuid4())
        out_path = os.path.join(app.config['UPLOAD_FOLDER'], f"generated_{uid}.html")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html_out)

        # Debug image
        debug = img.copy()
        for e in ast:
            cv2.rectangle(debug, (e['x'], e['y']), (e['x'] + e['w'], e['y'] + e['h']), (0, 180, 0), 2)
            cv2.putText(debug, f"{e['type']}", (e['x'], max(e['y'] - 6, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 0), 1)

        success, buffer = cv2.imencode('.png', debug)
        if not success:
            return "Error generating debug image", 500
        debug_b64 = base64.b64encode(buffer).decode('ascii')
        debug_b64 = f"data:image/png;base64,{debug_b64}"

        return render_template("result.html",
                               html_code=html_out,
                               download_path=os.path.basename(out_path),
                               debug_img=debug_b64,
                               raw_html=html_out)

    return render_template("upload.html")

@app.route("/download/<filename>")
def download(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
