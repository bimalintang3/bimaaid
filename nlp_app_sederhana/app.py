from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import re

app = Flask(__name__)

# =========================
# DATA LATIH
# =========================
teks = [
    "saya sangat senang dengan pelayanan ini",
    "produk ini benar benar memuaskan",
    "kualitas barang sangat bagus",
    "pengiriman cepat dan aman",
    "aplikasi ini mudah digunakan",
    "fitur yang tersedia sangat membantu",
    "tampilan web sangat menarik",

    "saya kecewa dengan produk ini",
    "pelayanan sangat buruk",
    "barang rusak saat diterima",
    "pengalaman belanja yang mengecewakan",
    "respon admin sangat lambat",
    "tidak sesuai dengan deskripsi",
    "kualitas produk sangat jelek"
]

label = [
    "Positif","Positif","Positif","Positif",
    "Positif","Positif","Positif",
    "Negatif","Negatif","Negatif","Negatif",
    "Negatif","Negatif","Negatif"
]

# =========================
# PREPROCESSING
# =========================
def bersihkan_teks(teks):
    teks = teks.lower()
    teks = re.sub(r'[^a-z\s]', '', teks)
    return teks

teks_bersih = [bersihkan_teks(t) for t in teks]

# =========================
# MODEL AI
# =========================
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000
)
X = vectorizer.fit_transform(teks_bersih)

model = MultinomialNB()
model.fit(X, label)

# =========================
# ROUTING
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    hasil = ""
    kalimat = ""
    confidence = 0

    if request.method == "POST":
        kalimat = request.form["kalimat"]
        kalimat_bersih = bersihkan_teks(kalimat)
        data = vectorizer.transform([kalimat_bersih])

        prediksi = model.predict(data)[0]
        probabilitas = model.predict_proba(data).max() * 100

        hasil = prediksi
        confidence = round(probabilitas, 2)

    return render_template(
        "index.html",
        hasil=hasil,
        kalimat=kalimat,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)
