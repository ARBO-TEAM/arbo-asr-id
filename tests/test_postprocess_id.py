import subprocess
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from postprocess_id import normalize_id_itn


class PostprocessIdTest(unittest.TestCase):
    def test_currency(self):
        cases = [
            ("lima belas ribu lima ratus rupiah", "Rp 15.500"),
            ("seratus ribu rupiah", "Rp 100.000"),
            ("dua juta lima ratus ribu rupiah", "Rp 2.500.000"),
            ("satu koma lima juta rupiah", "Rp 1.500.000"),
            ("seribu lima ratus rupiah", "Rp 1.500"),
            ("sejuta rupiah", "Rp 1.000.000"),
            ("sepuluh ribu rupiah", "Rp 10.000"),
            ("sebelas ribu dua ratus rupiah", "Rp 11.200"),
            ("nol rupiah", "Rp 0"),
            ("Lima Belas Ribu Rupiah.", "Rp 15.000."),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_percentages(self):
        cases = [
            ("diskon dua puluh persen", "diskon 20%"),
            ("pajak dua belas koma lima persen", "pajak 12,5%"),
            ("bunga nol koma nol lima persen", "bunga 0,05%"),
            ("cashback seratus persen", "cashback 100%"),
            ("potongan sebelas persen", "potongan 11%"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_units(self):
        cases = [
            ("lima ratus gram", "500gr"),
            ("dua kilogram", "2kg"),
            ("satu koma lima kilogram", "1,5kg"),
            ("dua ratus lima puluh mililiter", "250ml"),
            ("dua ratus lima puluh mili liter", "250ml"),
            ("satu koma lima liter", "1,5L"),
            ("nol koma lima liter", "0,5L"),
            ("tiga puluh sentimeter", "30cm"),
            ("dua puluh centimeter", "20cm"),
            ("seratus lima belas cm", "115cm"),
            ("seribu gram", "1000gr"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_counters_and_time(self):
        cases = [
            ("beli dua pcs", "beli 2 pcs"),
            ("pesan tiga pack", "pesan 3 pack"),
            ("ambil lima box", "ambil 5 box"),
            ("order dua cup", "order 2 cup"),
            ("isi enam botol", "isi 6 botol"),
            ("stok sepuluh gulung", "stok 10 gulung"),
            ("tunggu dua jam", "tunggu 2 jam"),
            ("jam delapan malam", "jam 8 malam"),
            ("buka jam tujuh pagi sampai jam sembilan malam", "buka jam 7 pagi sampai jam 9 malam"),
            ("beli satu gratis satu", "beli 1 gratis 1"),
            ("beli dua gratis satu", "beli 2 gratis 1"),
            ("beli dua kilogram gratis lima ratus gram", "beli 2kg gratis 500gr"),
            ("berlaku sampai tanggal tiga puluh bulan ini", "berlaku sampai tanggal 30 bulan ini"),
            ("pesanan nomor delapan untuk seratus porsi", "pesanan nomor 8 untuk 100 porsi"),
            ("dapat lima puluh pak", "dapat 50 pak"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_acronyms(self):
        cases = [
            ("bisa cod atau pesan via wa", "bisa COD atau pesan via WA"),
            ("sistem po wajib dp dulu", "sistem PO wajib DP dulu"),
            ("khusus member vip", "khusus member VIP"),
            ("Cod, Wa, Po, Dp, Vip!", "COD, WA, PO, DP, VIP!"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_realistic_umkm_sentences(self):
        cases = [
            (
                "uang diterima seratus ribu rupiah kembalian anda dua puluh tiga ribu lima ratus rupiah mohon periksa kembali struk belanja",
                "uang diterima Rp 100.000 kembalian anda Rp 23.500 mohon periksa kembali struk belanja",
            ),
            (
                "harga spesial lima belas ribu lima ratus rupiah per lima ratus gram bisa cod atau pesan langsung via wa",
                "harga spesial Rp 15.500 per 500gr bisa COD atau pesan langsung via WA",
            ),
            (
                "promo akhir pekan beli dua pcs diskon dua puluh lima persen berlaku sampai jam sembilan malam khusus member vip",
                "promo akhir pekan beli 2 pcs diskon 25% berlaku sampai jam 9 malam khusus member VIP",
            ),
            (
                "untuk po kue kering wajib dp lima puluh persen atau seratus lima puluh ribu rupiah per dua box",
                "untuk PO kue kering wajib DP 50% atau Rp 150.000 per 2 box",
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_boundary_safety_and_plain_prose(self):
        unchanged_sentences = [
            "",
            "   ",
            "satuan harga bersatu di toko kedua dan pertama",
            "seratusnya sudah habis terjual sejak kemarin",
            "seribuan dan puluhan pembeli datang bersamaan",
            "kode waktu polisi di dapur dan vipa tidak berubah",
            "salah satu cara terbaik untuk memulai usaha kecil",
            "terima kasih sudah berbelanja di toko kami",
            "belas kasihan dan tanda koma dipakai dalam kalimat",
            "kami buka setiap hari kecuali hari libur nasional",
            "dua orang datang membawa satu tas besar",
            "tahun 1945",
            "jam 8 malam",
            "jam 08 malam",
            "Rp 15.500",
            "nomor 007",
            "beli 2 pcs",
            "ada 50 ribu orang",
        ]
        for sentence in unchanged_sentences:
            with self.subTest(sentence=sentence):
                self.assertEqual(normalize_id_itn(sentence), sentence)

    def test_mixed_digit_and_indonesian_words(self):
        cases = [
            ("50 ribu rupiah", "Rp 50.000"),
            ("2 juta lima ratus ribu rupiah", "Rp 2.500.000"),
            ("150 juta rupiah", "Rp 150.000.000"),
            ("1 koma 5 juta rupiah", "Rp 1.500.000"),
            ("2 juta 500 ribu rupiah", "Rp 2.500.000"),
            ("15 ribu 500 rupiah", "Rp 15.500"),
            ("15000 rupiah", "Rp 15.000"),
            ("12 koma 5 persen", "12,5%"),
            ("0 koma 05 persen", "0,05%"),
            ("0 koma nol 5 persen", "0,05%"),
            ("40 juta koma sembilan sembilan persen", "40000000,99%"),
            ("250 mililiter", "250ml"),
            ("500 gram", "500gr"),
            ("20 persen", "20%"),
            ("5 kilogram", "5kg"),
            ("20 centimeter", "20cm"),
            ("1 koma 5 liter", "1,5L"),
            ("beli 2 ribu pcs", "beli 2000 pcs"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_spoken_consecutive_digits_before_persen(self):
        cases = [
            ("sembilan sembilan persen", "99%"),
            ("lima nol persen", "50%"),
            ("satu nol nol persen", "100%"),
            ("diskon sembilan sembilan persen", "diskon 99%"),
            ("minimal lima nol persen", "minimal 50%"),
            ("empat puluh juta koma sembilan sembilan persen", "40000000,99%"),
            ("satu dua ratus persen", "satu 200%"),
            ("dua puluh lima persen", "25%"),
            ("satu dua tiga empat persen", "satu dua tiga 4%"),
            ("minimal satu nol nol persen", "minimal 100%"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_conservative_nonword_corrections(self):
        cases = [
            ("pendera merah putih", "bendera merah putih"),
            ("Pendera merah putih", "Bendera merah putih"),
            ("PENDERA", "BENDERA"),
            ("baca puku baru", "baca buku baru"),
            ("Puku tulis", "Buku tulis"),
            ("beli dua punggos nasi", "beli 2 bungkus nasi"),
            ("satu punggus rokok", "satu bungkus rokok"),
            ("bungus plastik", "bungkus plastik"),
            ("ambil di kudang belakang", "ambil di gudang belakang"),
            ("rokok kudang garam satu", "rokok gudang garam satu"),
            ("Kudang Garam", "Gudang Garam"),
            ("kudanggaran filter", "gudang garam filter"),
            ("Kudanggaran", "Gudang garam"),
            ("di cuba dulu", "dicoba dulu"),
            ("Di cuba dulu", "Dicoba dulu"),
            ("boleh dicuba sekarang", "boleh dicoba sekarang"),
            ("Dicuba lagi", "Dicoba lagi"),
            ("tuh juribu rupiah", "Rp 7.000"),
            ("dua puluh tuh juribu rupiah", "Rp 27.000"),
            ("dua puluh tuh ciribu rupiah", "Rp 27.000"),
            ("harga nampelas ribu rupiah", "harga Rp 16.000"),
            ("diskon nampelas persen", "diskon 16%"),
            ("Nampelas orang", "Enam belas orang"),
            ("punggos, puku, pendera!", "bungkus, buku, bendera!"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_id_itn(raw), expected)

    def test_valid_indonesian_words_untouched(self):
        unchanged = [
            "pukul delapan pagi",
            "pendekar silat dari desa",
            "bung karno dan kuda putih",
            "kudanya berlari cepat",
            "kudangnya sudah penuh",
            "pukulan keras",
            "dicubai",
            "tuh\njuribu",
        ]
        for sentence in unchanged:
            with self.subTest(sentence=sentence):
                self.assertEqual(normalize_id_itn(sentence), sentence)

    def test_cli_output(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "postprocess_id.py"),
                "harga lima belas ribu rupiah via wa",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "harga Rp 15.000 via WA")


if __name__ == "__main__":
    unittest.main()
