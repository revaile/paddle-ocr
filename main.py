from flask import Flask, request, jsonify, render_template_string
import cv2
import numpy as np
import re
from paddleocr import PaddleOCR

app = Flask(__name__)

# -------- LOAD OCR SEKALI SAJA --------
ocr = PaddleOCR(
    lang='en',
    use_textline_orientation=True
)

def normalize(t):
    return t.lower().replace(" ", "").replace(":", "")


def map_ktp_fields(texts):
    data = {
        "provinsi": "",
        "kota_kabupaten": "",
        "nik": "",
        "nama": "",
        "tempat_lahir": "",
        "tanggal_lahir": "",
        "jenis_kelamin": "",
        "golongan_darah": "",
        "alamat": "",
        "rt": "",
        "rw": "",
        "kelurahan_desa": "",
        "kecamatan": "",
        "agama": "",
        "status_perkawinan": "",
        "pekerjaan": "",
        "kewarganegaraan": "",
        "berlaku_hingga": ""
    }

    joined = " ".join(texts)
    upper_joined = joined.upper()

    # ===================== MASTER REFERENSI PROVINSI =====================
    daftar_provinsi = [
        "ACEH","SUMATERA UTARA","SUMATERA BARAT","RIAU","JAMBI",
        "SUMATERA SELATAN","BENGKULU","LAMPUNG","BANGKA BELITUNG",
        "KEPULAUAN RIAU","DKI JAKARTA","JAWA BARAT","JAWA TENGAH",
        "DI YOGYAKARTA","JAWA TIMUR","BANTEN","BALI","NTB","NTT",
        "KALIMANTAN BARAT","KALIMANTAN TENGAH","KALIMANTAN SELATAN",
        "KALIMANTAN TIMUR","KALIMANTAN UTARA","SULAWESI UTARA",
        "SULAWESI TENGAH","SULAWESI SELATAN","SULAWESI TENGGARA",
        "GORONTALO","SULAWESI BARAT","MALUKU","MALUKU UTARA","PAPUA","PAPUA BARAT"
    ]

    # ------------------- PROVINSI SMART -------------------
    for t in texts:
        u = t.upper()
        if u.startswith("PROVINSI"):
            data["provinsi"] = u.replace("PROVINSI", "").strip(" :")
            break

    # fallback cocokkan ke list provinsi
    if data["provinsi"] == "":
        for p in daftar_provinsi:
            if p in upper_joined:
                data["provinsi"] = p
                break

        # fallback terakhir: ambil 2 baris pertama bila uppercase panjang
        if data["provinsi"] == "":
            for t in texts[:3]:
                if t.isupper() and len(t) > 5:
                    data["provinsi"] = t.strip()
                    break

    # ------------------- KOTA / KAB -------------------
    # ------------------- KOTA / KAB SUPER SMART -------------------
    for t in texts:
        u = t.upper()
        if "KOTA" in u or "KAB" in u:
            clean = (
                u.replace("KOTA", "")
                .replace("KABUPATEN", "")
                .strip(" :")
            )
            if len(clean) > 2 and "PROVINSI" not in clean:
                data["kota_kabupaten"] = clean
                break

        # fallback kalau masih kosong (contoh: JAKARTA BARAT)
        if data["kota_kabupaten"] == "":
            arah = ["BARAT","TIMUR","SELATAN","UTARA","PUSAT"]
            for t in texts:
                u = t.upper()
                if any(a in u for a in arah) and len(u) > 5 and "PROVINSI" not in u:
                    data["kota_kabupaten"] = u.strip(" :")
                    break

        # fallback tambahan: baris setelah provinsi
        if data["kota_kabupaten"] == "":
            for i, t in enumerate(texts):
                if "PROVINSI" in texts[i].upper():
                    if i+1 < len(texts):
                        candidate = texts[i+1].upper().strip(" :")
                        if len(candidate) > 3:
                            data["kota_kabupaten"] = candidate
                    break


    # ------------------- NIK SUPER STRONG -------------------
    nik = re.findall(r"\b\d{16}\b", upper_joined.replace(" ", ""))
    if nik:
        data["nik"] = nik[0]

    # fallback: cari angka 12–16 digit (kalau OCR hapus spasi)
    if data["nik"] == "":
        nik2 = re.findall(r"\d{12,18}", upper_joined)
        if nik2:
            data["nik"] = nik2[0]

    # ------------------- NAMA SUPER SMART -------------------
    for i, t in enumerate(texts):
        if "NAMA" in t.upper() and i + 1 < len(texts):
            v = texts[i + 1].replace(":", "").strip()
            if len(v) > 2 and not any(x in v.upper() for x in ["NIK","LAHIR","ALAMAT","RT","RW"]):
                data["nama"] = v
            break

    # fallback nama:
    if data["nama"] == "":
        candidates = []
        for t in texts:
            u = t.upper()
            # kandidat nama biasanya huruf besar semua dan lebih dari 2 kata
            if u.isupper() and len(u) > 5 and not any(label in u for label in [
                "PROVINSI","KOTA","NIK","TEMPAT","LAHIR","ALAMAT","KECAMATAN",
                "KEL","DESA","AGAMA","STATUS","PEKERJAAN","KEWARGA"
            ]):
                candidates.append(t)

        if candidates:
            data["nama"] = candidates[0].strip()

    # ------------------- TEMPAT / TGL LAHIR SUPER SMART -------------------
    for i, t in enumerate(texts):
        u = t.upper()

        if "LAHIR" in u:
            candidate = t
            if i+1 < len(texts):
                candidate += " " + texts[i+1]

            candidate = candidate.replace(":", " ")

            match = re.search(r"([A-Z\s]+),\s*(\d{2}-\d{2}-\d{4})", candidate.upper())
            if match:
                data["tempat_lahir"] = match.group(1).strip()
                tanggal = match.group(2).strip()

                # potong kalau ketempelan Gol Darah
                tanggal = tanggal.split("GOL")[0].strip()
                data["tanggal_lahir"] = tanggal
            break


    # ------------------- JENIS KELAMIN -------------------
    if "LAKI" in upper_joined:
        data["jenis_kelamin"] = "LAKI-LAKI"
    if "PEREMPUAN" in upper_joined:
        data["jenis_kelamin"] = "PEREMPUAN"

    # ------------------- GOL DARAH -------------------
    gol = re.findall(r"\b(A|B|AB|O)\b", upper_joined.replace(" ", ""))
    if gol:
        data["golongan_darah"] = gol[0]

    # ------------------- ALAMAT -------------------
    for i, t in enumerate(texts):
        if "ALAMAT" in t.upper() and i + 1 < len(texts):
            data["alamat"] = texts[i+1].replace(":", "").strip()
            break

    # ------------------- RT / RW -------------------
    rr = re.findall(r"(\d{1,3})\s*/\s*(\d{1,3})", joined)
    if rr:
        data["rt"], data["rw"] = rr[0]

    # ------------------- KEL / DESA & KECAMATAN SUPER SMART -------------------
    kecamatan_candidates = []

    for i, t in enumerate(texts):
        u = t.upper()

        # --- Kel / Desa ---
        if "KEL" in u or "DESA" in u:
            if i+1 < len(texts):
                val = texts[i+1].replace(":", "").strip()

                if len(val) > 2 and val.isalpha():
                    data["kelurahan_desa"] = val

                    # kandidat kecamatan = baris setelahnya lagi
                    if i+2 < len(texts):
                        kecand = texts[i+2].strip()

                        if (
                            len(kecand) > 2 
                            and kecand.isalpha() 
                            and kecand.upper() not in ["ISLAM","LAKILAKI","PEREMPUAN"]
                        ):
                            kecamatan_candidates.append(kecand)

        # --- Kecamatan normal ---
        if "KECAMATAN" in u or "KACAMATAN" in u or "KEC" in u:
            if i+1 < len(texts):
                val = texts[i+1].replace(":", "").strip()
                if len(val) > 2:
                    data["kecamatan"] = val


    # ---- fallback kecamatan ----
    if data["kecamatan"] == "" and kecamatan_candidates:
        data["kecamatan"] = kecamatan_candidates[0]


    # ---- fallback terakhir: jika kelurahan muncul 2x, kecamatan = yang kedua ----
    if data["kecamatan"] == "" and data["kelurahan_desa"]:
        seen = 0
        for t in texts:
            if data["kelurahan_desa"].upper() in t.upper():
                seen += 1
                if seen == 2:
                    data["kecamatan"] = t.strip()
                    break


    # ------------------- AGAMA -------------------
    if "ISLAM" in upper_joined:
        data["agama"] = "ISLAM"
    elif "KRISTEN" in upper_joined:
        data["agama"] = "KRISTEN"
    elif "HINDU" in upper_joined:
        data["agama"] = "HINDU"
    elif "BUDDHA" in upper_joined:
        data["agama"] = "BUDDHA"

    # ------------------- STATUS -------------------
    if "BELUM KAWIN" in upper_joined:
        data["status_perkawinan"] = "BELUM KAWIN"
    elif "KAWIN" in upper_joined:
        data["status_perkawinan"] = "KAWIN"

    # ------------------- PEKERJAAN -------------------
    for i, t in enumerate(texts):
        if "PEKERJAAN" in t.upper() and i+1 < len(texts):
            data["pekerjaan"] = texts[i+1].replace(":", "").strip()
            break

    # ------------------- KEWARGANEGARAAN -------------------
    if "WNI" in upper_joined:
        data["kewarganegaraan"] = "WNI"
    elif "WNA" in upper_joined:
        data["kewarganegaraan"] = "WNA"

    # ------------------- BERLAKU HINGGA -------------------
    exp = re.findall(r"\d{2}-\d{2}-\d{4}", upper_joined)
    if exp:
        data["berlaku_hingga"] = exp[-1]
    if "SEUMUR" in upper_joined:
        data["berlaku_hingga"] = "SEUMUR HIDUP"

    return data




# -------- SIMPLE UI (opsional) --------
HTML = """
<h2>📄 OCR KTP (Flask + PaddleOCR)</h2>

<form method="POST" enctype="multipart/form-data">
  <input type="file" name="image" accept="image/*" required>
  <button type="submit">Upload & OCR</button>
</form>

{% if raw %}
<h3>Raw OCR</h3>
<pre>{{raw}}</pre>

<h3>Data KTP</h3>
<pre>{{data}}</pre>
{% endif %}
"""


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "image" not in request.files:
            return "No image part", 400

        file = request.files["image"]
        if file.filename == "":
            return "No selected file", 400

        img_bytes = np.frombuffer(file.read(), np.uint8)
        if img_bytes.size == 0:
            return "File kosong / tidak valid", 400

        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return "Gagal membaca gambar", 400

        result = ocr.predict(img)

        all_texts = []
        for res in result:
            all_texts.extend(res["rec_texts"])

        mapped = map_ktp_fields(all_texts)

        return render_template_string(HTML, raw=all_texts, data=mapped)

    return render_template_string(HTML, raw=None, data=None)


# -------- API --------
@app.route("/api/ocr", methods=["POST"])
def api():
    try:
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "message": "image is required",
                "data": None
            }), 400

        file = request.files["image"]

        img_bytes = np.frombuffer(file.read(), np.uint8)
        if img_bytes.size == 0:
            return jsonify({
                "success": False,
                "message": "image file is empty / invalid",
                "data": None
            }), 400

        img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({
                "success": False,
                "message": "cannot decode image",
                "data": None
            }), 400

        result = ocr.predict(img)

        all_texts = []
        for res in result:
            all_texts.extend(res["rec_texts"])

        mapped = map_ktp_fields(all_texts)

        return jsonify({
            "success": True,
            "message": "OCR processed successfully",
            "data": {
                "raw_text": all_texts,
                "ktp_data": mapped
            }
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e),
            "data": None
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
