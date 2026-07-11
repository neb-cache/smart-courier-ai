import json

import streamlit as st
import streamlit.components.v1 as components


SLIDES = [
    {
        "title": "Smart Courier AI",
        "subtitle": "Simulasi Navigasi Kurir Cerdas dengan BFS, A*, Rute Sadar Cuaca, Machine Learning, Neural Network, dan Minimax",
        "presenter": "Penyaji 1",
        "bullets": [
            "Proyek akhir kecerdasan buatan",
            "Simulasi berbasis web menggunakan Streamlit",
            "Menggabungkan pencarian AI formal dan visualisasi peta dunia nyata",
        ],
        "notes": "Buka presentasi dengan satu kalimat besar: aplikasi ini adalah simulasi kurir cerdas yang menggabungkan beberapa metode AI dalam satu sistem.",
    },
    {
        "title": "Latar Belakang Masalah",
        "subtitle": "Jarak terpendek belum tentu menjadi rute terbaik",
        "presenter": "Penyaji 1",
        "bullets": [
            "Pemilihan rute kurir bukan hanya soal jarak paling pendek",
            "Rintangan, cuaca, macet, dan keputusan sistem memengaruhi kualitas rute",
            "Dibutuhkan sistem rekomendasi rute yang bisa dijelaskan",
        ],
        "notes": "Jelaskan bahwa kurir butuh rute yang masuk akal, bukan hanya garis terpendek. Faktor cuaca dan macet bisa membuat rute lain lebih baik.",
    },
    {
        "title": "Tujuan Project",
        "subtitle": "Simulasi lengkap untuk capstone kecerdasan buatan",
        "presenter": "Penyaji 1",
        "bullets": [
            "Mensimulasikan navigasi kurir cerdas",
            "Membandingkan BFS, A*, dan A* sadar cuaca",
            "Menampilkan rute pada grid dan peta OpenStreetMap",
            "Menambahkan prediksi energi dan modul game AI",
        ],
        "notes": "Tegaskan bahwa proyek ini bukan hanya demo peta, tetapi paket AI: search, probability, ML, neural network, dan adversarial AI.",
    },
    {
        "title": "Ruang Lingkup Sistem",
        "subtitle": "Grid formal AI ditambah perluasan peta jalan nyata",
        "presenter": "Penyaji 1",
        "bullets": [
            "State space formal berbentuk grid 8x8",
            "Agen kurir bergerak dari gudang menuju customer",
            "Rintangan dan risiko cuaca memengaruhi pemilihan rute",
            "Peta jalan nyata dipakai sebagai perluasan geospasial",
        ],
        "notes": "Bedakan dua dunia: grid 8x8 untuk state space formal, dan peta jalan asli untuk visualisasi dan routing real-road.",
    },
    {
        "title": "Pemodelan State Space",
        "subtitle": "Cara masalah kurir diubah menjadi masalah pencarian AI",
        "presenter": "Penyaji 1",
        "bullets": [
            "Initial State: koordinat awal gudang, contoh (0, 0)",
            "Action: bergerak atas, bawah, kiri, atau kanan",
            "Transition Model: setiap gerakan mengubah satu sel grid",
            "Goal Test: posisi kurir sama dengan koordinat customer",
            "Path Cost: biaya gerak ditambah biaya risiko jika ada",
        ],
        "notes": "Contohkan dari (0, 0), aksi Right menjadi (0, 1). Ini membantu dosen melihat state, action, transition, goal test, dan cost.",
    },
    {
        "title": "BFS",
        "subtitle": "Algoritma pembanding dasar tanpa perkiraan arah",
        "presenter": "Penyaji 1",
        "bullets": [
            "BFS berarti Breadth-First Search",
            "Mencari rute secara bertingkat dari titik awal",
            "Tidak memakai perkiraan arah menuju tujuan",
            "Cocok sebagai algoritma pembanding",
            "Bisa memeriksa banyak node",
        ],
        "notes": "BFS itu adil dan sistematis, tapi bisa boros karena tidak tahu arah tujuan.",
    },
    {
        "title": "A* dan Manhattan Distance",
        "subtitle": "Pencarian terarah dengan bantuan heuristic",
        "presenter": "Penyaji 2",
        "bullets": [
            "A* memakai biaya rute dan perkiraan jarak",
            "Rumus: f(n) = g(n) + h(n)",
            "h(n) memakai Manhattan Distance",
            "Lebih terarah dibanding BFS",
        ],
        "formula": "f(n) = g(n) + h(n)",
        "notes": "Jelaskan g(n) sebagai biaya yang sudah ditempuh, h(n) sebagai perkiraan sisa jarak, dan f(n) sebagai total prioritas.",
    },
    {
        "title": "A* Sadar Cuaca",
        "subtitle": "Rute mempertimbangkan risiko, bukan hanya jarak terpendek",
        "presenter": "Penyaji 2",
        "bullets": [
            "Menambahkan penalty cuaca dan penalty macet",
            "Rute bisa lebih panjang, tetapi lebih aman secara risiko",
            "Weighted Cost = Jarak + Weather Penalty + Traffic Penalty",
            "Lebih cocok untuk rekomendasi rute berbasis risiko",
        ],
        "formula": "Weighted Cost = Jarak + Weather Penalty + Traffic Penalty",
        "notes": "Tekankan trade-off: recommended route boleh lebih panjang kalau total risiko lebih rendah.",
    },
    {
        "title": "Risiko Cuaca Bayesian",
        "subtitle": "Cuaca memengaruhi peluang macet",
        "presenter": "Penyaji 2",
        "bullets": [
            "Cuaca memengaruhi probabilitas macet",
            "P(Traffic | Weather) berarti peluang macet jika cuaca tertentu terjadi",
            "Cerah, Hujan Ringan, Hujan Sedang, Hujan Deras",
            "Probabilitas bersifat simulasi, bukan data cuaca langsung",
        ],
        "formula": "P(Traffic | Weather)",
        "notes": "Sebutkan bahwa peluang macet tergantung cuaca. Ini simulasi edukasi, bukan API cuaca live.",
    },
    {
        "title": "Machine Learning dan Neural Network",
        "subtitle": "Modul prediksi sisa energi kurir",
        "presenter": "Penyaji 2",
        "bullets": [
            "Linear Regression memprediksi sisa energi kurir",
            "MLPRegressor berperan sebagai Neural Network sederhana",
            "Input: panjang rute, jumlah obstacle, dan cuaca",
            "Output: prediksi persentase sisa energi",
            "Menggunakan data sintetis untuk kebutuhan edukasi",
        ],
        "notes": "Jelaskan bahwa prediksi energi memakai data sintetis agar konsep machine learning dan neural network bisa ditunjukkan.",
    },
    {
        "title": "Tic-Tac-Toe AI",
        "subtitle": "Pengambilan keputusan melawan pemain lain",
        "presenter": "Penyaji 2",
        "bullets": [
            "Permainan mini terbuka setelah kurir mencapai pelanggan",
            "Human = X",
            "AI = O",
            "AI memakai algoritma Minimax",
            "Alpha-Beta Pruning mengurangi pencarian yang tidak perlu",
        ],
        "notes": "Hubungkan Tic-Tac-Toe dengan materi adversarial search: AI memilih langkah sambil memperhitungkan lawan.",
    },
    {
        "title": "Terobosan Peta Interaktif",
        "subtitle": "Dari garis lurus menjadi rute jalan nyata",
        "presenter": "Penyaji 3",
        "bullets": [
            "Versi awal memakai garis lurus dari grid ke peta",
            "Masalah: rute bisa menembus gedung, taman, atau pemakaman",
            "Diperbaiki dengan jaringan jalan dari OpenStreetMap",
            "OSMnx + NetworkX menghitung rute pada road graph",
            "Folium menampilkan peta interaktif",
        ],
        "notes": "Ini slide demo utama. Tunjukkan bahwa rute sekarang mengikuti jalan, bukan garis yang menembus area tidak realistis.",
    },
    {
        "title": "Rekomendasi Rute yang Bisa Dijelaskan",
        "subtitle": "Sistem tidak hanya memberi hasil, tetapi juga alasan",
        "presenter": "Penyaji 3",
        "bullets": [
            "Sistem menjelaskan alasan rute dipilih",
            "Menampilkan nama jalan yang dilewati",
            "Menampilkan biaya berbobot risiko",
            "Menampilkan koridor berisiko yang dihindari",
            "Membedakan rute terpendek dan rute rekomendasi",
        ],
        "notes": "Tekankan explainable AI: pengguna bisa membaca alasan route dipilih, bukan hanya menerima output.",
    },
    {
        "title": "Tantangan Teknis yang Berhasil Diperbaiki",
        "subtitle": "Perbaikan engineering agar demo stabil",
        "presenter": "Penyaji 3",
        "bullets": [
            "Peta sempat hilang setelah kalkulasi rute",
            "Diperbaiki dengan render Folium HTML melalui components.html",
            "Garis rute sempat tidak muncul",
            "Diperbaiki melalui validasi koordinat dan PolyLine",
            "Rute grid dipisahkan dari rute jalan nyata",
        ],
        "notes": "Cerita singkat proses debugging: masalah iframe, geometry route, polyline, dan pemisahan route grid dengan route jalan.",
    },
    {
        "title": "Kesimpulan dan Ide Pengembangan",
        "subtitle": "Hasil project dan rencana berikutnya",
        "presenter": "Penyaji 3",
        "bullets": [
            "Proyek memenuhi kebutuhan capstone kecerdasan buatan",
            "Menggabungkan search, probabilitas, ML, neural network, minimax, dan peta",
            "Pengembangan: API cuaca dan traffic real-time",
            "Pengembangan: optimasi banyak kurir dan prioritas pengiriman",
            "Pengembangan: dataset historis dan model energi lebih pintar",
        ],
        "notes": "Tutup dengan kuat: proyek sudah mencakup banyak metode AI dan punya arah pengembangan realistis.",
    },
]


DICTIONARY = [
    ("BFS", "Breadth-First Search, mencari rute level demi level dari titik awal."),
    ("A*", "Algoritma pencarian yang memakai biaya dan perkiraan jarak."),
    ("Heuristic", "Perkiraan sederhana untuk membantu memilih arah pencarian."),
    ("Manhattan Distance", "Jarak grid dari beda baris ditambah beda kolom."),
    ("Node", "Titik dalam graph, bisa sel grid atau titik jalan."),
    ("Edge", "Hubungan antar titik, misalnya segmen jalan."),
    ("Weighted Cost", "Biaya total setelah jarak ditambah penalty risiko."),
    ("Weather Penalty", "Tambahan biaya akibat risiko cuaca simulasi."),
    ("Traffic Penalty", "Tambahan biaya akibat peluang macet simulasi."),
    ("Bayesian Probability", "Peluang yang dibaca berdasarkan kondisi tertentu."),
    ("Machine Learning", "Metode komputer belajar pola dari data."),
    ("Neural Network", "Model prediksi berlapis untuk pola yang lebih kompleks."),
    ("Minimax", "Algoritma game yang memilih langkah terbaik sambil memperhitungkan lawan."),
    ("Alpha-Beta Pruning", "Teknik memotong cabang pencarian yang tidak perlu."),
    ("OpenStreetMap", "Peta terbuka dari komunitas."),
    ("OSMnx", "Pustaka untuk mengambil jaringan jalan dari OpenStreetMap."),
    ("NetworkX", "Pustaka untuk menghitung graph seperti jaringan jalan."),
    ("Folium", "Pustaka untuk membuat peta interaktif."),
    ("Route Geometry", "Daftar koordinat pembentuk garis rute di peta."),
    ("Session State", "Penyimpanan sementara Streamlit agar data tetap ada saat rerun."),
]


FLOW = [
    ("Penyaji 1 - isi nama", "Slide 1-6", "Latar belakang, tujuan, state space, BFS", "Mulai dari masalah dan model dasar AI.", "3 menit"),
    ("Penyaji 2 - isi nama", "Slide 7-11", "A*, rute sadar cuaca, Bayes, ML, NN, Minimax", "Jelaskan metode AI dan rumus kunci.", "3-4 menit"),
    ("Penyaji 3 - isi nama", "Slide 12-15", "Peta interaktif, perbaikan bug, explainability, kesimpulan", "Tunjukkan terobosan peta dan penutup.", "3 menit"),
]


def build_deck_html():
    payload = {
        "slides": SLIDES,
        "dictionary": DICTIONARY,
        "flow": FLOW,
    }
    data_json = json.dumps(payload)
    return f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
:root {{
  --bg: #06080f;
  --panel: #101827;
  --panel2: #16233a;
  --text: #f8fafc;
  --muted: #a9b4c7;
  --blue: #38bdf8;
  --red: #ef4444;
  --line: rgba(148, 163, 184, .22);
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  min-height: 100vh;
  background:
    radial-gradient(circle at 15% 10%, rgba(56, 189, 248, .20), transparent 28%),
    radial-gradient(circle at 90% 18%, rgba(239, 68, 68, .16), transparent 24%),
    linear-gradient(135deg, #05070d 0%, #0b1020 52%, #111827 100%);
  color: var(--text);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  overflow: hidden;
}}
.deck-shell {{
  width: min(1420px, 96vw);
  height: 94vh;
  margin: 3vh auto;
  display: grid;
  grid-template-rows: auto 1fr auto;
  gap: 14px;
}}
.topbar, .bottombar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}}
.brand {{
  display: flex;
  align-items: center;
  gap: 12px;
  font-weight: 900;
  letter-spacing: .02em;
}}
.brand-mark {{
  width: 38px;
  height: 38px;
  border-radius: 10px;
  background: linear-gradient(135deg, var(--blue), var(--red));
  box-shadow: 0 10px 30px rgba(56, 189, 248, .2);
}}
.controls {{
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  justify-content: flex-end;
}}
button, select {{
  background: rgba(15, 23, 42, .86);
  color: var(--text);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px 13px;
  font-weight: 800;
  outline: none;
}}
button:hover {{ border-color: var(--blue); cursor: pointer; }}
button:disabled {{ opacity: .45; cursor: not-allowed; }}
select {{ min-width: 250px; }}
.slide-stage {{
  position: relative;
  border: 1px solid rgba(56, 189, 248, .32);
  border-radius: 24px;
  overflow: hidden;
  background:
    linear-gradient(135deg, rgba(15, 23, 42, .98), rgba(17, 24, 39, .94)),
    repeating-linear-gradient(90deg, transparent 0 80px, rgba(255,255,255,.02) 81px 82px);
  box-shadow: 0 30px 90px rgba(0,0,0,.48);
}}
.slide-stage::before {{
  content: "";
  position: absolute;
  inset: 0;
  background:
    linear-gradient(90deg, rgba(56,189,248,.12), transparent 32%),
    linear-gradient(180deg, transparent, rgba(239,68,68,.08));
  pointer-events: none;
}}
.slide {{
  position: relative;
  height: 100%;
  display: grid;
  grid-template-columns: 1.05fr .55fr;
  gap: 34px;
  padding: 64px 72px;
}}
.kicker {{
  color: var(--blue);
  font-weight: 900;
  letter-spacing: .08em;
  text-transform: uppercase;
  font-size: 13px;
}}
h1 {{
  font-size: clamp(48px, 5vw, 88px);
  line-height: .94;
  margin: 16px 0 14px;
  letter-spacing: -.04em;
}}
.subtitle {{
  color: #cbd5e1;
  font-size: clamp(18px, 1.6vw, 28px);
  line-height: 1.35;
  max-width: 850px;
}}
.presenter {{
  display: inline-flex;
  align-items: center;
  width: fit-content;
  margin: 28px 0 20px;
  padding: 8px 14px;
  border-radius: 999px;
  border: 1px solid rgba(239, 68, 68, .45);
  background: rgba(239, 68, 68, .16);
  color: #fecaca;
  font-weight: 900;
}}
ul {{
  margin: 12px 0 0;
  padding-left: 24px;
}}
li {{
  margin: 13px 0;
  color: #f1f5f9;
  font-size: clamp(19px, 1.8vw, 30px);
  line-height: 1.2;
}}
.side-panel {{
  align-self: stretch;
  border-left: 1px solid var(--line);
  padding-left: 30px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.formula {{
  border: 1px solid rgba(56, 189, 248, .35);
  border-radius: 16px;
  padding: 18px;
  background: rgba(2, 6, 23, .52);
  color: #bae6fd;
  font-family: "Cascadia Code", Consolas, monospace;
  font-size: 24px;
}}
.notes {{
  color: var(--muted);
  line-height: 1.45;
  font-size: 17px;
}}
.progress {{
  height: 10px;
  flex: 1;
  background: rgba(148, 163, 184, .2);
  border-radius: 999px;
  overflow: hidden;
}}
.progress span {{
  display: block;
  height: 100%;
  width: 0;
  background: linear-gradient(90deg, var(--blue), var(--red));
}}
.count {{
  color: #e2e8f0;
  font-weight: 900;
  min-width: 110px;
}}
.modal {{
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 23, .82);
  display: none;
  align-items: center;
  justify-content: center;
  padding: 32px;
  z-index: 9;
}}
.modal.open {{ display: flex; }}
.modal-card {{
  width: min(1100px, 94vw);
  max-height: 84vh;
  overflow: auto;
  border: 1px solid var(--line);
  border-radius: 20px;
  background: #0f172a;
  padding: 24px;
  box-shadow: 0 30px 100px rgba(0,0,0,.58);
}}
table {{
  width: 100%;
  border-collapse: collapse;
  color: var(--text);
}}
th, td {{
  text-align: left;
  padding: 12px;
  border-bottom: 1px solid rgba(148, 163, 184, .18);
  vertical-align: top;
}}
th {{ color: #93c5fd; }}
.hint {{ color: var(--muted); font-size: 14px; }}
@media (max-width: 900px) {{
  body {{ overflow: auto; }}
  .deck-shell {{ height: auto; }}
  .slide {{ grid-template-columns: 1fr; padding: 34px; }}
  .side-panel {{ border-left: 0; padding-left: 0; border-top: 1px solid var(--line); padding-top: 20px; }}
}}
</style>
</head>
<body>
<div class="deck-shell">
  <div class="topbar">
    <div class="brand"><div class="brand-mark"></div><div>Smart Courier AI <span class="hint">/presentation</span></div></div>
    <div class="controls">
      <button id="startBtn">Mulai</button>
      <button id="prevBtn">Sebelumnya</button>
      <select id="jumpSelect"></select>
      <button id="nextBtn">Berikutnya</button>
      <button id="overviewBtn">Ringkasan</button>
      <button id="dictBtn">Kamus Istilah</button>
      <button id="flowBtn">Alur 3 Penyaji</button>
    </div>
  </div>
  <main class="slide-stage">
    <section class="slide">
      <div>
        <div class="kicker" id="kicker"></div>
        <h1 id="title"></h1>
        <div class="subtitle" id="subtitle"></div>
        <div class="presenter" id="presenter"></div>
        <ul id="bullets"></ul>
      </div>
      <aside class="side-panel">
        <div>
          <div class="kicker">Catatan Pembicara</div>
          <p class="notes" id="notes"></p>
        </div>
        <div id="formula" class="formula" style="display:none;"></div>
      </aside>
    </section>
  </main>
  <div class="bottombar">
    <div class="count" id="count"></div>
    <div class="progress"><span id="progressBar"></span></div>
    <div class="hint">Keyboard: panah kiri/kanan. Gunakan F11 untuk mode layar penuh.</div>
  </div>
</div>

<div class="modal" id="modal">
  <div class="modal-card">
    <div class="topbar">
      <h2 id="modalTitle" style="margin:0;"></h2>
      <button id="closeModal">Tutup</button>
    </div>
    <div id="modalBody"></div>
  </div>
</div>

<script>
const DATA = {data_json};
let current = 0;

const els = {{
  kicker: document.getElementById("kicker"),
  title: document.getElementById("title"),
  subtitle: document.getElementById("subtitle"),
  presenter: document.getElementById("presenter"),
  bullets: document.getElementById("bullets"),
  notes: document.getElementById("notes"),
  formula: document.getElementById("formula"),
  count: document.getElementById("count"),
  progressBar: document.getElementById("progressBar"),
  jumpSelect: document.getElementById("jumpSelect"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  modal: document.getElementById("modal"),
  modalTitle: document.getElementById("modalTitle"),
  modalBody: document.getElementById("modalBody")
}};

function escapeHtml(value) {{
  return String(value).replace(/[&<>"']/g, match => ({{
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;"
  }}[match]));
}}

function renderSlide() {{
  const slide = DATA.slides[current];
  els.kicker.textContent = `Slide ${{current + 1}} dari ${{DATA.slides.length}}`;
  els.title.textContent = slide.title;
  els.subtitle.textContent = slide.subtitle || "";
  els.presenter.textContent = slide.presenter;
  els.bullets.innerHTML = slide.bullets.map(item => `<li>${{escapeHtml(item)}}</li>`).join("");
  els.notes.textContent = slide.notes;
  if (slide.formula) {{
    els.formula.style.display = "block";
    els.formula.textContent = slide.formula;
  }} else {{
    els.formula.style.display = "none";
  }}
  els.count.textContent = `Slide ${{current + 1}} / ${{DATA.slides.length}}`;
  els.progressBar.style.width = `${{((current + 1) / DATA.slides.length) * 100}}%`;
  els.jumpSelect.value = current;
  els.prevBtn.disabled = current === 0;
  els.nextBtn.disabled = current === DATA.slides.length - 1;
}}

function goTo(index) {{
  current = Math.max(0, Math.min(DATA.slides.length - 1, index));
  renderSlide();
}}

DATA.slides.forEach((slide, index) => {{
  const option = document.createElement("option");
  option.value = index;
  option.textContent = `Slide ${{index + 1}}: ${{slide.title}}`;
  els.jumpSelect.appendChild(option);
}});

document.getElementById("startBtn").addEventListener("click", () => goTo(0));
els.prevBtn.addEventListener("click", () => goTo(current - 1));
els.nextBtn.addEventListener("click", () => goTo(current + 1));
els.jumpSelect.addEventListener("change", event => goTo(Number(event.target.value)));
document.addEventListener("keydown", event => {{
  if (event.key === "ArrowRight") goTo(current + 1);
  if (event.key === "ArrowLeft") goTo(current - 1);
}});

function openModal(title, html) {{
  els.modalTitle.textContent = title;
  els.modalBody.innerHTML = html;
  els.modal.classList.add("open");
}}
document.getElementById("closeModal").addEventListener("click", () => els.modal.classList.remove("open"));
els.modal.addEventListener("click", event => {{
  if (event.target === els.modal) els.modal.classList.remove("open");
}});

document.getElementById("overviewBtn").addEventListener("click", () => {{
  const rows = DATA.slides.map((slide, index) => `
    <tr><td>${{index + 1}}</td><td>${{escapeHtml(slide.title)}}</td><td>${{escapeHtml(slide.presenter)}}</td><td>${{escapeHtml(slide.bullets[0])}}</td></tr>
  `).join("");
  openModal("Ringkasan Semua Slide", `<table><thead><tr><th>Slide</th><th>Judul</th><th>Penyaji</th><th>Kalimat Pembuka</th></tr></thead><tbody>${{rows}}</tbody></table>`);
}});

document.getElementById("dictBtn").addEventListener("click", () => {{
  const rows = DATA.dictionary.map(([term, meaning]) => `
    <tr><td><strong>${{escapeHtml(term)}}</strong></td><td>${{escapeHtml(meaning)}}</td></tr>
  `).join("");
  openModal("Kamus Istilah Teknis", `<table><thead><tr><th>Istilah</th><th>Penjelasan sederhana</th></tr></thead><tbody>${{rows}}</tbody></table>`);
}});

document.getElementById("flowBtn").addEventListener("click", () => {{
  const rows = DATA.flow.map(row => `
    <tr><td>${{escapeHtml(row[0])}}</td><td>${{escapeHtml(row[1])}}</td><td>${{escapeHtml(row[2])}}</td><td>${{escapeHtml(row[3])}}</td><td>${{escapeHtml(row[4])}}</td></tr>
  `).join("");
  openModal("Alur Presentasi untuk 3 Orang", `<table><thead><tr><th>Penyaji</th><th>Slide</th><th>Fokus</th><th>Arahan Bicara</th><th>Durasi</th></tr></thead><tbody>${{rows}}</tbody></table>`);
}});

renderSlide();
</script>
</body>
</html>
    """


def render_presentation_deck():
    st.markdown(
        """
<style>
section.main > div {
    padding-top: 0.75rem;
}
[data-testid="stHeader"] {
    background: transparent;
}
</style>
""",
        unsafe_allow_html=True,
    )
    components.html(build_deck_html(), height=900, scrolling=False)
