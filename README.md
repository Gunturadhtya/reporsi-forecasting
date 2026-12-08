# Forecasting RePorsi - versi 18 bulan (Ops 1)

Horizon: t = 1..12 = 12 bulan Deployment (29 Des 2025 – 28 Des 2026), + proyeksi lanjutan ilustratif t = 13..36.
Biaya: RAB_RePorsi.xlsx baris per baris (rab_costs.py). Build Rp270.118.802 di t = 0, Run Rp284.331.568 di t = 1..12.

Jalankan (butuh numpy, scipy, pandas, pyyaml, matplotlib):

    python rab_costs.py     # cek pembagian RAB = subtotal Rp554.450.370
    python scenarios.py     # 3 skenario -> scenario_*.csv, grafik
    python montecarlo.py    # 10.000 run, seed 67 -> montecarlo_*.csv, grafik
    python risk.py          # register 17 risiko, matriks, dampak
    python sensitivity.py   # tornado 4 metrik
    python features.py      # peringkat 9 fitur, paket fitur, waktu rilis terbaik
    python compare_scale.py # skala proposal vs potensi penuh

params.yaml          = POTENSI PENUH (dipakai semua skrip; tanpa batas UMKM pada Live Pilot)
params_proposal.yaml = skala proposal (10 UMKM, 5.000 mahasiswa, pilot maks 2 UMKM)

Perubahan dari versi 6 bulan: lihat catatan penulis di dokumen Bab 4 & Bab 8.

## Risiko pangan dan reputasi

R-O3 menangguhkan listing satu mitra dan membebankan biaya investigasi. R-B6 membedakan keluhan yang meluas setelah insiden terkonfirmasi dari rumor independen yang belum terverifikasi. Parameter kedua profil bersifat asumsi pilot. Peluang dasar insiden per tahun aktif 8%, peluang keluhan meluas setelah insiden 35%, dan peluang rumor independen per tahun aktif 5%. Setelah publikasi meluas, 50% pengguna tersisa terpapar dan 40% dari kelompok terpapar menunda pemesanan. Dampak tambahan berkurang separuh setiap dua bulan. Dampak langsung pangan mengikuti asumsi lama. Model mengizinkan maksimum satu insiden pangan dan satu rumor independen sepanjang masing-masing lintasan simulasi, termasuk periode lanjutan.

Skenario memakai nilai harapan bulanan untuk pengguna, kapasitas dan biaya sebelum menghitung penjualan. Monte Carlo juga mengacak bulan kejadian dan eskalasi, sehingga hasil dapat memperlihatkan kejutan pada bulan tertentu. Kolom bulanan `food_event`, `food_escalation` dan `independent_rumor` berisi peluang pada skenario dan indikator 0/1 pada simulasi. Biaya respons masuk ke biaya program, NPV dan SROI. Register menilai dampak marjinal (perubahan asumsi dasar ke pesimistis). Untuk menilai beratnya satu kejadian, lihat uji tekanan bulan ke-6 pada tabel di bawah.

Kalibrasi saat pilot menggunakan jumlah insiden terverifikasi per periode aktif, proporsi kasus yang meluas, jangkauan unik pembeli lokal, perubahan pesanan ulang, hari listing ditahan dan biaya respons. Kelompokkan unggahan ulang tentang kejadian yang sama dalam satu kasus.

| Kejadian bulan ke-6 | Porsi selesai setahun | Pendapatan UMKM | Biaya respons |
|---|---:|---:|---:|
| Tanpa kejadian pangan atau reputasi | 20.273 | Rp164,74 juta | Rp0 |
| Insiden lokal | 15.171 | Rp123,28 juta | Rp1,50 juta |
| Insiden dan keluhan meluas | 14.244 | Rp115,75 juta | Rp2,50 juta |
| Rumor independen | 18.995 | Rp154,36 juta | Rp1,00 juta |

Jalankan `python stress_reputasi.py` untuk mereproduksi tabel. Profil dasar memakai 7 hari penangguhan satu mitra per insiden dan biaya pemeriksaan Rp1,5 juta. Biaya komunikasi Rp1 juta dibebankan sekali per isu yang meluas. Asumsi lama kehilangan langsung 30% pengguna bertahan hingga akhir simulasi sehingga ikut menentukan besarnya kerugian bersyarat.
