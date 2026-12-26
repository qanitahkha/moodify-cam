"""Pemetaan emosi ke rekomendasi musik."""
import random
from urllib.parse import quote, quote_plus

EMOJI = {"Angry": "😠", "Disgust": "🤢", "Fear": "😨", "Happy": "😄",
         "Neutral": "😐", "Sad": "😢", "Surprise": "😲"}
LANGS = ["Indonesia", "Barat", "Instrumental"]
# dipakai saat pengguna memilih "Bantu ubah suasana"
LIFT = {"Sad": "Happy", "Angry": "Neutral", "Fear": "Neutral", "Disgust": "Happy"}


def _mood(vibe, bpm, indo, barat, instr):
    return {"vibe": vibe, "bpm": bpm,
            "tracks": {"Indonesia": indo, "Barat": barat, "Instrumental": instr}}


MUSIC_DB = {
    "Happy": _mood("Upbeat Pop / Feel-Good Dance", "110-128 BPM",
        ["Beraksi - Kotak", "Bahagia - GAC", "Laskar Pelangi - Nidji", "Dia - Anji"],
        ["Happy - Pharrell Williams", "Levitating - Dua Lipa", "Uptown Funk - Mark Ronson",
         "Can't Stop the Feeling - Justin Timberlake"],
        ["Canon in D - Pachelbel", "Spring - Vivaldi", "Eine kleine Nachtmusik - Mozart"]),
    "Sad": _mood("Acoustic / Healing Ballad", "65-85 BPM",
        ["Sial - Mahalini", "Runtuh - Feby Putri", "Komang - Raim Laode", "Evaluasi - Hindia"],
        ["Fix You - Coldplay", "Glimpse of Us - Joji", "Someone Like You - Adele",
         "Let Her Go - Passenger"],
        ["Gymnopedie No.1 - Satie", "Nuvole Bianche - Ludovico Einaudi", "Moonlight Sonata - Beethoven"]),
    "Angry": _mood("Cool Down / Ambient", "60-90 BPM",
        ["Monokrom - Tulus", "Diri - Tulus", "Rehat - Kunto Aji", "Tenang - Yura Yunita"],
        ["Numb - Linkin Park", "Let It Be - The Beatles", "Three Little Birds - Bob Marley",
         "Banana Pancakes - Jack Johnson"],
        ["Weightless - Marconi Union", "Air on the G String - Bach", "Gymnopedie No.3 - Satie"]),
    "Neutral": _mood("Lo-Fi / Chill Study", "75-95 BPM",
        ["Hati-Hati di Jalan - Tulus", "Akad - Payung Teduh", "Zona Nyaman - Fourtwnty",
         "Secukupnya - Hindia"],
        ["Best Part - Daniel Caesar", "Sunflower - Post Malone", "Yellow - Coldplay"],
        ["Lofi Study Beats - Lofi Girl", "Merry Christmas Mr. Lawrence - Ryuichi Sakamoto",
         "Experience - Ludovico Einaudi"]),
    "Surprise": _mood("Synth-Pop / Energetic", "115-132 BPM",
        ["Lathi - Weird Genius", "Lagi Syantik - Siti Badriah", "Meraih Bintang - Via Vallen"],
        ["Blinding Lights - The Weeknd", "As It Was - Harry Styles", "Physical - Dua Lipa",
         "Take On Me - a-ha"],
        ["William Tell Overture - Rossini", "Turkish March - Mozart"]),
    "Fear": _mood("Ambient / Piano", "55-72 BPM",
        ["Manusia Kuat - Tulus", "Pilu Membiru - Kunto Aji", "Niscaya - Bilal Indrajaya"],
        ["Here Comes the Sun - The Beatles", "Rainbow - Kacey Musgraves"],
        ["River Flows in You - Yiruma", "Clair de Lune - Debussy", "Spiegel im Spiegel - Arvo Part"]),
    "Disgust": _mood("Fresh Indie / Acoustic Jazz", "90-108 BPM",
        ["Dekat di Hati - RAN", "Selamat Pagi - RAN", "Anugerah Terindah - Sheila on 7"],
        ["Sunday Morning - Maroon 5", "Put Your Records On - Corinne Bailey Rae",
         "Valerie - Amy Winehouse"],
        ["Take Five - Dave Brubeck", "So What - Miles Davis"]),
}


def pick(mood, langs, n, seed):
    pool = [t for lang in langs for t in MUSIC_DB[mood]["tracks"][lang]]
    random.Random(seed).shuffle(pool)
    return pool[:n]


def links(track):
    return ("https://www.youtube.com/results?search_query=" + quote_plus(track),
            "https://open.spotify.com/search/" + quote(track))
