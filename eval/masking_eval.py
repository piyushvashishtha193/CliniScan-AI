"""
How many names does the masking miss, and how many ordinary words and medicines does it hide by mistake?

    python -m eval.masking_eval

Made-up sentences, with the names and places in [brackets]. Each one is checked as written, in lower case (the text Whisper's
Hindi output turns into has no capital letters), and some are in Devanagari. No name is given to the masking beforehand:
in the app the selected patient's own name is always masked.
"""

import re

from app.services import redaction
from app.services.romanize import romanize

NAMED = """
[Ramesh], aap baithiye. Raat ko neend aati hai?
[Priya] ji, dawai li aapne?
Main [Pooja] hoon.
Meri beti ka naam [Kavita] hai.
[Suresh Kumar] ne bheja hai.
Dr. [Anil Mehta] ne dawai di thi.
[Kavita] ko kal se bukhar hai.
Ye mere husband [Vikram Singh] hain.
Namaste, main [Rohit Agarwal] hoon. Do din se khansi hai.
[Mohammed Irfan] naam hai mera, umar 40.
Mere bhai [Deepak] ko bhi sugar hai.
[Lakshmi Iyer] ki report aa gayi?
Doctor [Reddy] ne X-ray karwaya tha.
[Fatima Begum] ke saath aayi hoon.
Mera beta [Arjun] teen saal ka hai.
[Gurpreet Kaur] meri saas hain.
Kal [Sanjay] bhaiya ne dawai laakar di.
[Harish], report dikhao.
Mrs. [Nair] ka BP high tha.
Patient ka naam [Abdul Rahman] hai.
Aap [Meena Joshi] hain na?
Unka naam [Thomas Mathew] hai.
[Savitri] aunty ko chakkar aaya.
Main [Zoya] bol rahi hoon.
Mere pati [Manoj Tiwari] ko chest pain hua.
[Nisha] ka sugar 180 tha.
[Rakesh Yadav], umar 52 saal.
Sister [Mary] ne injection lagaya.
Yeh [Aisha Khan] ki mummy hain.
[Venkatesh] sir ko bula do.
Mera naam [Thangaraj] hai.
Dr. [Lalthanpuia] ne bola tha.
[Zubeida] ji, aaiye.
Main [Tenzin Dolma] hoon.
Mere husband [Bhaskaran] ko fever hai.
[Asha] ko khansi hai.
[Kiran] ji, baithiye.
[Jyoti Sharma] ka test hua.
[Lal Singh] ko dard hai.
""".strip().splitlines()

NAMED_HINDI = """
[रमेश], आप बैठिए।
[प्रिया] जी, दवाई ली आपने?
मैं [पूजा] हूँ।
[सुरेश कुमार] ने भेजा है।
डॉक्टर [अनिल मेहता] ने बोला था।
डॉ. [वर्मा] ने दवाई दी थी।
[राजेश] को कल से बुखार है।
मेरे पति [विक्रम सिंह] हैं।
मेरी बेटी का नाम [काव्या] है।
[फातिमा] को चक्कर आया।
[संजय गुप्ता] की report आ गई?
सिस्टर [मैरी] ने injection लगाया।
[आशा] को खांसी है।
मेरे भाई [इमरान] को sugar है।
[सीता देवी] के साथ आई हूँ।
""".strip().splitlines()

PLACES = """
Main [Jaipur] se aaya hoon.
Hum [Lucknow] se aaye hain, train se.
Ghar [Malviya Nagar] mein hai.
Mera address hai [24, Shanti Nagar, Tonk Road, Jaipur].
Hum [Indore] mein rehte hain.
Pehle [Kanpur] mein ilaaj chala tha.
[Gandhi Colony] ke paas clinic hai unka.
Beta [Bangalore] mein kaam karta hai.
[House number 45], [Ram Gali] mein rehta hoon.
Address: [Flat 302, Green Park Apartments, Sector 21, Noida 201301].
Ghar ka pata [12/4, Lajpat Nagar, Delhi] likh lijiye.
Main [Sector 15] se aayi hoon.
[Karol Bagh] wale doctor ko dikhaya tha.
Hum [Patna] ke rehne wale hain.
Shaadi [Udaipur] mein thi, wahan khana khaya.
[Civil Lines] mein flat hai mera.
""".strip().splitlines()

ORDINARY = """
Raat mein 101 tak jaata hai. Halki khansi hai aur poore sharir mein dard hai.
Agar 3 din mein fever nahi utra to CBC aur dengue test karwa lena.
Subah khali pet lena hai, shaam ko khane ke baad.
Pet mein dard hai. Ulti bhi hui thi do baar.
Kal se saans phool rahi hai. Seedhi chadhne par zyada.
Theek hai, dawai likh raha hoon. Paanch din leni hai.
Kabhi kabhi chakkar aata hai. Neend bhi nahi aati.
Ghutne mein sujan hai. Chalne mein dikkat hoti hai.
Sugar ki dawai chal rahi hai. Metformin subah shaam.
Gale mein kharash hai. Thoda thoda bukhar bhi hai.
Pehle bhi aisa hua tha. Tab Dolo li thi.
Khoon ki jaanch karwa lijiye. Report lekar aaiye.
Aankh laal hai aur jalan ho rahi hai.
Aankhon ki jyoti kam ho gayi hai.
Ghar mein puja thi, tab se thakan hai.
Umar 45 saal hai. Das din se bukhar hai.
Hari sabzi khaiye aur bina namak ka khana.
Haath neela pad gaya tha. Laal daane bhi hain.
Main bahut moti ho gayi hoon.
Sara din thakan rehti hai, aaram nahi milta.
Bachpan mein kali khansi hui thi.
Suraj ki roshni mein baitha karo.
Doctor sahab, haan ji, abhi theek hai. Nahi ji, aur kuch nahi.
Dr ne bola tha ki dawai band karo.
Doctor ko dikhaya tha, doctor bole aaram karo.
Mata ji ko sugar hai, pita ji ko BP.
Main theek hoon. Main thak gayi hoon.
Main diabetic hoon aur main pregnant hoon.
Mere pati ko kal chest pain hua. Mere husband subah se so rahe hain.
Meri beti kal se kuch nahi kha rahi.
Meri mummy ko thyroid hai, papa ko asthma.
Namak kam kijiye. Roz tees minute walk kijiye.
Pantoprazole subah khali pet, Azithromycin teen din.
Penicillin se allergy hai, rash ho jaate hain.
X-ray theek hai, ECG normal hai. Follow up ek hafte baad.
Pregnancy test negative tha. Period do mahine se nahi aaya.
Bachche ko teeka lagwana hai. Doodh theek se pee raha hai.
Hello, how can I help you this morning? I have had diarrhoea for three days.
Any pain in your tummy? Yes, mainly on the left side, doctor.
Take one tablet twice a day after food, and drink plenty of water.
Road accident mein ghutne mein chot lagi thi. Gali mein gir gaya tha.
Mujhe pata nahi, kab se hai. Pata chala ki sugar hai.
Bete ko hospital le gaya tha, phir ghar gaya.
Urine culture mein colony count ek lakh hai. Platelets 150000 hain.
Park mein roz walk karta hoon. Room number 5 mein jaiye, bed number 12 hai.
Mandi se sabzi laata hoon. Uska surat peela pad gaya tha.
Sector ke log dawai nahi lete. Phase 2 mein chemotherapy hogi.
""".strip().splitlines()

ORDINARY_HINDI = """
रात को पेशाब के लिए उठना पड़ता है। वजन भी कम हो गया है।
आँखों की ज्योति कम हो गई है।
दस दिन से बुखार है, उमर पैंतालीस साल।
डॉक्टर को दिखाया था, डॉक्टर ने दवाई दी।
माता जी को शुगर है। हाँ जी, ठीक है।
मैं ठीक हूँ। मेरे पति को कल से खांसी है।
हरी सब्जी खाइए, बिना नमक का खाना।
सारा दिन थकान रहती है, आराम नहीं मिलता।
मेटफॉर्मिन सुबह शाम, पैंटोप्राजोल खाली पेट।
एक हफ्ते बाद रिपोर्ट लेकर आइए।
""".strip().splitlines()

# Medicines that are not in app/services/medicines.py, so only the words around them can tell
NEW_MEDICINES = """zifi aciloc nicip sumo enzoflam chymoral cefolac althrocin febrex maxtra solvin tixylix novamox moxclav zithrox azax storvas aztor concor
    nebicard nicardia olmezest cilacar janumet istamet trajenta forxiga glizid reclimet thyrox sompraz nexpro rablet happi ganaton cyclopam buscopan drotin
    sporlac vizylac cefdinir etodolac piroxicam baclofen tizanidine lisinopril""".split()
MEDICINE_SENTENCES = ("Mujhe {} se allergy hai.", "{} li thi, do baar.", "{} likh raha hoon, din mein do baar.", "Kya aap {} le rahe hain?", "Toh {} nahi lena.",
                      "Patient takes {} daily.", "I am allergic to {}.", "{} chal rahi hai abhi.", "Subah {} aur raat ko aaram.", "Maine kal {} khayi thi.", "{} band kar dijiye.",
                      "{} se ulti ho gayi thi.", "{} din mein do baar khaane ke baad.", "{} continue kijiye.", "Continue {} for five days.", "Stop {} for now.")
# Surnames that are not in app/services/indian_names.py: only spaCy or a phrase like "mera naam" can find them
RARE_NAMES = """Xaxa Lalrinpui Thangjam Fernandes D'Souza Kerketta Zothanpuii Oinam Ningthoujam Tirkey Lakra Minz Marak Sangma Konyak Bhutia Lepcha Pegu Doley
    Basumatary Brahma Hembrom Murmu Soren Tudu Gomes Lobo Pinto Rebello Coelho Joseph Mathew Varghese Kurian Chacko Ouseph Philipose Ittoop Nongrum Lyngdoh""".split()
NAME_SENTENCES = ("{} ko teen din se bukhar hai.", "{} ne dawai li hai.", "{} ji, dawai li aapne?", "Mera naam {} hai.", "Dr. {} ne Crocin likhi thi.", "Patient {} came with fever.",
                  "{} 500 mg lete hain.", "{} dawai le rahe hain.", "Meri patni {} ko allergy hai.", "This is {} speaking.")


def check_filled(words, sentences, analyzer):
    """(sentences where the word was hidden, sentences in all)"""
    hidden = [word not in redaction.Redactor(analyzer).redact(sentence.format(word)) for word in words for sentence in sentences]
    return sum(hidden), len(hidden)


def check_names(lines, analyzer):
    """(names masked, names in all, the ones missed, other words hidden). A name counts as masked only if no part of it is left."""
    total, missed, extra = 0, [], []
    for line in lines:
        plain = romanize(line.replace("[", "").replace("]", ""))
        name = romanize(" ".join(re.findall(r"\[(.+?)\]", line)))
        redactor = redaction.Redactor(analyzer)
        masked = redactor.redact(plain)
        total += 1
        if any(re.search(rf"\b{re.escape(part)}\b", masked) for part in re.findall(r"\w+", name)):
            missed.append(name)
        extra += [w for value in redactor.mapping.values() for w in re.findall(r"\w+", value) if w.lower() not in re.findall(r"\w+", name.lower())]
    return total - len(missed), total, missed, extra


def check_ordinary(lines, analyzer):
    """Everything that was hidden, although no line has a name."""
    hidden = []
    for line in lines:
        redactor = redaction.Redactor(analyzer)
        redactor.redact(romanize(line))
        hidden += redactor.mapping.values()
    return hidden


def run(analyzer):
    lower = [line.lower() for line in NAMED]
    names = {"As written": check_names(NAMED, analyzer), "Lower case": check_names(lower, analyzer),
             "Hindi letters": check_names(NAMED_HINDI, analyzer), "Places as written": check_names(PLACES, analyzer),
             "Places in lower case": check_names([line.lower() for line in PLACES], analyzer)}
    hidden = {"As written": check_ordinary(ORDINARY, analyzer), "Lower case": check_ordinary([x.lower() for x in ORDINARY], analyzer),
              "Hindi letters": check_ordinary(ORDINARY_HINDI, analyzer)}
    return names, hidden


def main():
    analyzer = redaction.load_analyzer()
    names, hidden = run(analyzer)
    for kind, (ok, total, missed, extra) in names.items():
        print(f"{kind}: {ok} of {total} names masked. Missed: {', '.join(missed) or 'none'}. Also hidden: {', '.join(extra) or 'nothing'}")
    for kind, words in hidden.items():
        print(f"{kind}: {len(words)} ordinary words hidden by mistake. {', '.join(words)}")
    print("New medicines: hidden by mistake in {} of {} sentences".format(*check_filled([m.capitalize() for m in NEW_MEDICINES], MEDICINE_SENTENCES, analyzer)))
    print("Rare surnames: hidden in {} of {} sentences".format(*check_filled(RARE_NAMES, NAME_SENTENCES, analyzer)))


if __name__ == "__main__":
    main()
