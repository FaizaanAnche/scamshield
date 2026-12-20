"""Generate the SYNTHETIC starter dataset (data/hinglish_seed.csv).

Why it exists: so the whole pipeline can run end-to-end before you have collected real
messages. It is built from hand-written templates with random slot values, so it is far
easier than real-world data. NEVER report scores from this file as project results.
Replace/extend it with real labeled messages (see docs/labeling_guide.md).

Usage:  python scripts/00_generate_seed_dataset.py            (rewrites data/hinglish_seed.csv)
"""
import random
import string
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scamshield.config import SEED_FILE  # noqa: E402
from scamshield.obfuscation import random_obfuscate  # noqa: E402

SEED = 7
N_SCAM, N_SPAM, N_SAFE = 220, 140, 240
OBFUSCATE_SCAM_P = 0.30
OBFUSCATE_SPAM_P = 0.08

BANKS = ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "PNB", "Kotak Bank", "Bank of Baroda", "Canara Bank"]
NAMES = ["Rahul", "Priya", "Amit", "Neha", "Sandeep", "Pooja", "Vikram", "Anjali", "Ravi", "Sunita", "Karan", "Meera"]
STORES = ["StyleHub", "FreshMart", "MegaMobiles", "FitZone", "UrbanKart", "SpiceGarden", "BookNest", "TechBazaar"]
PLACES = ["canteen", "library", "station", "mall", "college gate", "office", "cafe", "bus stand"]
THINGS = ["maths", "physics", "DBMS", "OS", "chemistry", "economics", "statistics"]
MERCHANTS = ["Zomato", "Amazon", "a grocery store", "a fuel station", "an online store"]
WORDS = ["kyc", "update", "verify", "claim", "secure", "refund", "reward", "bank", "login", "apply", "offer"]


class Slots(dict):
    def __init__(self, rng):
        super().__init__()
        self.r = rng

    def __missing__(self, key):
        r = self.r
        gen = {
            "bank": lambda: r.choice(BANKS),
            "name": lambda: r.choice(NAMES),
            "store": lambda: r.choice(STORES),
            "place": lambda: r.choice(PLACES),
            "thing": lambda: r.choice(THINGS),
            "merchant": lambda: r.choice(MERCHANTS),
            "amt_big": lambda: r.choice(["10,000", "25,000", "50,000", "1,00,000", "5 lakh", "25 lakh", "2,50,000"]),
            "amt_small": lambda: r.choice(["499", "1,250", "2,000", "3,500", "750", "8,999", "300"]),
            "amt": lambda: r.choice(["450", "1,200", "2,999", "5,000", "12,500", "780", "3,150"]),
            "amt2": lambda: r.choice(["8,420", "15,300", "42,010", "6,775", "1,05,200"]),
            "time": lambda: r.choice(["10", "11", "12", "2", "3", "4", "5", "6", "7"]),
            "mins": lambda: r.choice(["10", "15", "20", "30", "45"]),
            "pct": lambda: r.choice(["20", "30", "40", "50", "60", "70"]),
            "date": lambda: r.choice(["12/04", "05/05", "18-Jun", "2 Jul", "kal", "30/11", "01-Dec"]),
            "otp": lambda: "".join(r.choice(string.digits) for _ in range(6)),
            "d4": lambda: "".join(r.choice(string.digits) for _ in range(4)),
            "id": lambda: "".join(r.choice(string.digits) for _ in range(7)),
            "phone": lambda: (r.choice(["9", "8", "7", "6"]) + "".join(r.choice(string.digits) for _ in range(9)))
            if r.random() < 0.7 else
            (lambda d: d[:5] + " " + d[5:])(r.choice(["9", "8", "7"]) + "".join(r.choice(string.digits) for _ in range(9))),
            "link": lambda: self.phish_link(),
            "safe_link": lambda: r.choice(["https://www.sbi.co.in", "https://www.hdfcbank.com", "https://www.bescom.co.in",
                                            "https://www.irctc.co.in", "https://www.uidai.gov.in"]),
        }[key]
        val = gen()
        self[key] = val
        return val

    def phish_link(self):
        r = self.r
        rand = "".join(r.choice(string.ascii_letters + string.digits) for _ in range(6))
        w = lambda: r.choice(WORDS)  # noqa: E731
        return r.choice([
            f"bit.ly/{rand}", f"tinyurl.com/{w()}-{w()}", f"http://{r.choice(['sbi','hdfc','icici','axis','pnb'])}-{w()}.in",
            f"https://{w()}-{w()}.xyz/{w()}", f"cutt.ly/{rand}", f"https://{w()}-{w()}.top/{rand}",
        ])


# (template, language) per scam type -------------------------------------------------
SCAM = {
    "kyc": [
        ("{bank} customer, aapka KYC expire ho gaya hai. Account aaj raat band ho jayega. Abhi update karein: {link}", "hinglish"),
        ("{bank} Alert: Aapka PAN card update nahi hai, account 24 ghante me block hoga. Click karein {link}", "hinglish"),
        ("{name} ji aapka {bank} KYC pending hai. Turant verify karein warna account suspend. Call {phone}", "hinglish"),
        ("URGENT: {bank} net banking band hone wali hai. KYC complete karne ke liye {link} par login karein.", "hinglish"),
        ("Aapke Aadhaar aur PAN link nahi hain, {bank} account freeze hoga. Abhi link karein: {link}", "hinglish"),
        ("Your {bank} account will be blocked today. Update your KYC immediately: {link}", "english"),
        ("Aapka {bank} account verify karna baaki hai. 2 ghante me update nahi kiya to khata band ho jayega. {link}", "hinglish"),
        ("KYC update karo nahi to SIM band ho jayegi. Abhi call karein {phone}", "hinglish"),
        ("Dear {bank} user, your PAN is not linked. Account suspended in 24 hours. Verify now {link}", "english"),
    ],
    "lottery": [
        ("Badhai ho! Aapne Rs {amt_big} ka inam jeeta hai. Claim karne ke liye {link} par click karein.", "hinglish"),
        ("Congratulations! Aapka mobile number KBC lucky draw me select hua hai. {amt_big} jeetne ke liye {phone} par call karein.", "hinglish"),
        ("WhatsApp lucky draw: Aapne Rs {amt_big} jeete hain. Processing fee Rs 500 bhejein aur paise paayein. {link}", "hinglish"),
        ("You have won Rs {amt_big} in the Lucky Draw! Claim now: {link}", "english"),
        ("Aap {amt_big} ke winner hain! Apna naam aur bank details {phone} par bhejein.", "hinglish"),
        ("Free iPhone jeetne ka mauka! Aaj hi {link} par register karein, sirf aaj ke liye.", "hinglish"),
        ("Dear winner, your number won Rs {amt_big} in our mega prize. Send details to {phone} to receive cash.", "english"),
    ],
    "job": [
        ("Ghar baithe kamao Rs {amt_small} har din! Part time job, koi experience nahi chahiye. WhatsApp karein {phone}", "hinglish"),
        ("Work from home job. Daily Rs {amt_small} payment. Registration fee Rs 300. Join: {link}", "hinglish"),
        ("Hiring! Data entry job, salary {amt_big}/month. Pehle registration fee deni hogi. Contact {phone}", "hinglish"),
        ("Like aur subscribe karke paise kamaye. Task complete karo, Rs {amt_small} turant. Telegram: {link}", "hinglish"),
        ("Aapka resume shortlist hua hai. Joining ke liye security deposit Rs 1500 bhejein. Call {phone}", "hinglish"),
        ("Part time job offer: earn Rs {amt_small} daily by rating products. Pay Rs 200 to activate account. {link}", "english"),
    ],
    "loan": [
        ("Pre-approved loan Rs {amt_big} bina documents ke! Sirf 5 minute me paisa account me. Apply: {link}", "hinglish"),
        ("Instant loan chahiye? Aadhaar se turant {amt_big} milega. Pehle processing fee Rs 999 pay karein. {link}", "hinglish"),
        ("Aapka loan approve ho gaya hai. Disbursal ke liye insurance charge Rs 2000 bhejein. Call {phone}", "hinglish"),
        ("Low CIBIL? No problem! Loan Rs {amt_big} guaranteed. Abhi apply karein {link}", "hinglish"),
        ("Your personal loan of Rs {amt_big} is approved. Pay Rs 1500 file charge to receive funds. {link}", "english"),
    ],
    "delivery": [
        ("Aapka parcel customs me ruka hai. Delivery ke liye Rs 49 pay karein: {link}", "hinglish"),
        ("India Post: Aapka package deliver nahi ho paya. Address update karein {link} nahi to wapas bheja jayega.", "hinglish"),
        ("Your courier is on hold. Pay redelivery fee Rs 30 here: {link}", "english"),
        ("Aapka order atka hua hai, confirm karne ke liye OTP share karein aur {link} par address update karein.", "hinglish"),
        ("Package undelivered due to incomplete address. Update within 12 hours: {link}", "english"),
    ],
    "otp_phishing": [
        ("{bank} Support: Card block hone se bachane ke liye aapke phone par aaya OTP is number par bhejein: {phone}", "hinglish"),
        ("Aapke account se Rs {amt} debit ho rahe hain. Cancel karne ke liye OTP share karein {phone}", "hinglish"),
        ("Refund of Rs {amt} pending hai. OTP batayein aur paisa turant wapas aayega. Call {phone}", "hinglish"),
        ("Dear customer, aapke credit card reward points aaj expire honge. Redeem karne ke liye {link} kholein aur card details daalein.", "hinglish"),
        ("{bank}: Unauthorised login detected. Share the OTP sent to your phone to secure your account. Call {phone}", "english"),
        ("Aapka UPI PIN expire ho gaya hai. Naya PIN set karne ke liye {link} par jaayein.", "hinglish"),
    ],
    "investment": [
        ("Guaranteed 3x returns in 30 din! Crypto trading group join karein: {link}", "hinglish"),
        ("Stock tips: Aaj ka sure-shot call, 100% profit. VIP group join karein {link}. Sirf Rs {amt_small} deposit.", "hinglish"),
        ("Sirf Rs {amt_small} lagao aur har hafte double karo. Limited seats. WhatsApp {phone}", "hinglish"),
        ("Bitcoin se ghar baithe lakhon kamaye. Free signup bonus {link}", "hinglish"),
        ("Invest Rs {amt_small} today and get Rs {amt_big} in 7 days. Guaranteed returns. Join {link}", "english"),
    ],
    "utility": [
        ("Dear consumer aapka bijli ka bill pending hai. Aaj raat 9:30 baje connection kat jayega. Turant call karein {phone}", "hinglish"),
        ("Electricity department: Aapka meter update nahi hai, supply band hogi. Update karein {link}", "hinglish"),
        ("Your gas connection will be disconnected today. Pay the pending bill via {link}", "english"),
        ("Bijli vibhag: Pichle bill ka bhugtan nahi hua. Aaj hi {phone} par contact karein varna connection kat diya jayega.", "hinglish"),
    ],
    "impersonation": [
        ("Aapke SIM ka verification baaki hai, 2 ghante me band ho jayegi. Call karein {phone}", "hinglish"),
        ("TRAI notice: aapke number se illegal activity hui hai. Police case se bachne ke liye {phone} par sampark karein.", "hinglish"),
        ("Aapke naam par ek parcel me drugs mile hain. CBI officer se baat karne ke liye abhi call karein {phone}", "hinglish"),
        ("This is a final notice from the cyber cell. Your Aadhaar is linked to a fraud case. Call {phone} immediately.", "english"),
    ],
}
SCAM_WEIGHTS = {"kyc": 40, "lottery": 28, "job": 26, "loan": 22, "delivery": 22, "otp_phishing": 28,
                "investment": 20, "utility": 18, "impersonation": 16}
OPENERS = ["", "", "", "Dear Customer, ", "URGENT: ", "Alert! ", "Notice: ", "Important: "]
CLOSERS = ["", "", "", " Jaldi karein.", " Aaj hi.", " T&C apply.", " Ignore na karein.", " Thank you."]
EN_CLOSERS = ["", "", " Act now.", " T&C apply.", " Thank you."]

SPAM = [
    ("Diwali sale shuru! Sabhi products par {pct}% tak ki chhoot. Shop at {store}.", "hinglish"),
    ("{store}: Flat {pct}% off on shirts aur jeans. Sirf is weekend. T&C apply.", "hinglish"),
    ("Naye batch ka admission shuru. {pct}% scholarship ke liye call karein {phone}.", "hinglish"),
    ("Aapke liye special recharge offer: Rs {amt} me 28 din ka plan. Abhi recharge karein app se.", "hinglish"),
    ("Gym membership par {pct}% discount. Limited period offer. Visit {store} Fitness.", "hinglish"),
    ("Free delivery on your first order! Code NEW{pct}. Order now on {store}.", "english"),
    ("Showroom me naye phones aaye hain, exchange offer ke saath. Visit {store} aaj hi.", "hinglish"),
    ("{store} Restaurant: Buy 1 Get 1 free every Tuesday. Reservation ke liye call karein {phone}.", "hinglish"),
    ("Get {pct}% off on your next purchase at {store}. Use code SAVE{pct}. Reply STOP to unsubscribe.", "english"),
    ("New arrivals are here! Visit {store} today and enjoy up to {pct}% off.", "english"),
    ("Join our free webinar on digital marketing this Saturday. Register at {store} Academy.", "english"),
    ("Admissions open for the 2027 batch. Call {phone} for details.", "english"),
    ("Shaadi season offer: jewellery par making charges me {pct}% ki chhoot. {store} Jewellers.", "hinglish"),
    ("Aapka favourite {store} ab online! Pehle order par {pct}% cashback. App download karein.", "hinglish"),
    ("Insurance plan lene par free health check-up. Details ke liye reply YES.", "hinglish"),
]

SAFE_CHAT = [
    ("Kal {time} baje {place} me milte hain, late mat hona {name}.", "hinglish"),
    ("Bhai {thing} ke notes bhej de, kal exam hai.", "hinglish"),
    ("Maa ne bola ghar jaldi aana, dinner ready hai.", "hinglish"),
    ("{name}, meeting {time} baje shift ho gayi hai, conference room B me aa jana.", "hinglish"),
    ("Happy birthday {name}! Party kab de raha hai?", "hinglish"),
    ("Paisa GPay kar diya, check kar lena.", "hinglish"),
    ("Office se nikal gaya hoon, {mins} min me pahunchta hoon.", "hinglish"),
    ("Assignment ki last date kal hai, tune submit kiya kya?", "hinglish"),
    ("Doctor ka appointment kal {time} baje confirm hai, report saath le aana.", "hinglish"),
    ("Bijli ka bill maine bhar diya, receipt WhatsApp kar raha hoon.", "hinglish"),
    ("Kya haal hai {name}? Weekend pe movie chalein?", "hinglish"),
    ("Train {mins} minute late hai, station pe wait mat karna.", "hinglish"),
    ("Tera charger mere paas reh gaya, kal de dunga.", "hinglish"),
    ("Project ka PPT ready hai, mail kar diya hai dekh lena.", "hinglish"),
    ("Sunday ko {name} ki shaadi hai, gift le liya kya?", "hinglish"),
    ("Rent Rs {amt} transfer kar diya hai, confirm kar dena.", "hinglish"),
    ("Class cancel ho gayi hai, {place} me milte hain.", "hinglish"),
    ("Cricket match ka score kya hai? Mujhe network nahi mil raha.", "hinglish"),
    ("Running late, will reach in {mins} minutes.", "english"),
    ("Can you send me the slides before the meeting at {time}?", "english"),
    ("Thanks for the help yesterday, really appreciate it {name}.", "english"),
    ("Lunch at {time}? Let me know if you are free.", "english"),
    ("Pitaji ko aaj hospital le jana hai, tu {time} baje free hai kya?", "hinglish"),
    ("Yaar {thing} ka lecture record kiya tha kya? Mujhse miss ho gaya.", "hinglish"),
]
SAFE_BANK = [
    ("Rs {amt} debited from A/c XX{d4} on {date}. Avl bal Rs {amt2}. If not you, call the number on your card. -{bank}", "english"),
    ("Rs {amt} credited to your A/c XX{d4} on {date} via UPI. -{bank}", "english"),
    ("{otp} is your OTP for transaction of Rs {amt} at {merchant}. Do not share this OTP with anyone. -{bank}", "english"),
    ("{otp} is your OTP to login to {bank} NetBanking. Valid for 10 minutes. Never share your OTP.", "english"),
    ("Your {bank} credit card statement of Rs {amt} is generated. Due date {date}. Pay via the official app.", "english"),
    ("Dear customer, aapke account se Rs {amt} {date} ko debit hue hain. Agar ye aapne nahi kiya to bank ki helpline par sampark karein. -{bank}", "hinglish"),
    ("{bank}: Aapka KYC update due hai. Kripya apni nazdiki branch jaayein ya official app use karein. Kisi ko OTP ya link share na karein.", "hinglish"),
    ("Aapki EMI Rs {amt} {date} ko deduct hogi. Kripya account me balance rakhein. -{bank}", "hinglish"),
    ("{bank} reminder: kabhi bhi OTP, PIN ya CVV kisi ke saath share na karein. Bank aapse ye kabhi nahi maangta.", "hinglish"),
]
SAFE_SERVICE = [
    ("Aapka order #{id} kal tak deliver ho jayega. Track karne ke liye app kholein.", "hinglish"),
    ("Your package will arrive today between 2 PM and 6 PM. Delivery partner: {name}. Share OTP {otp} only at the door.", "english"),
    ("Your electricity bill of Rs {amt} is due on {date}. Pay on the official portal {safe_link} or the app.", "english"),
    ("Bijli ka bill Rs {amt} {date} tak bharna hai. Official app se payment karein.", "hinglish"),
    ("Reminder: team stand-up kal {time} baje hai.", "hinglish"),
    ("Exam hall ticket ab portal par available hai, download kar lein.", "hinglish"),
    ("HR: Aapki joining date {date} hai, original documents saath laayein.", "hinglish"),
    ("Internship ke liye selected students ki list notice board par lagayi gayi hai.", "hinglish"),
    ("Your IRCTC ticket PNR {id} is confirmed. Check status at {safe_link}.", "english"),
    ("Your appointment with Dr. {name} is confirmed for {date} at {time} PM. Reply C to cancel.", "english"),
]


def fill(tpl: str, rng: random.Random) -> str:
    return tpl.format_map(Slots(rng))


def build() -> pd.DataFrame:
    rng = random.Random(SEED)
    rows, seen = [], set()

    def add(text, label, scam_type, lang):
        key = text.strip().lower()
        if key in seen:
            return False
        seen.add(key)
        rows.append({"text": text.strip(), "label": label, "scam_type": scam_type, "lang": lang, "source": "synthetic"})
        return True

    # scams
    quotas = {k: round(N_SCAM * w / sum(SCAM_WEIGHTS.values())) for k, w in SCAM_WEIGHTS.items()}
    for stype, quota in quotas.items():
        made, tries = 0, 0
        while made < quota and tries < quota * 50:
            tries += 1
            tpl, lang = rng.choice(SCAM[stype])
            text = rng.choice(OPENERS if lang == "hinglish" else ["", "", "Dear Customer, ", "ALERT: "]) + fill(tpl, rng)
            text += rng.choice(CLOSERS if lang == "hinglish" else EN_CLOSERS)
            if rng.random() < OBFUSCATE_SCAM_P:
                text = random_obfuscate(text, rng)
            made += add(text, "scam", stype, lang)

    # spam
    made, tries = 0, 0
    while made < N_SPAM and tries < N_SPAM * 60:
        tries += 1
        tpl, lang = rng.choice(SPAM)
        text = fill(tpl, rng)
        if rng.random() < OBFUSCATE_SPAM_P:
            text = random_obfuscate(text, rng)
        made += add(text, "spam", "none", lang)

    # safe: 45% chat, 30% bank (hard negatives), 25% service/work
    pools = [(SAFE_CHAT, 0.45), (SAFE_BANK, 0.30), (SAFE_SERVICE, 0.25)]
    for pool, share in pools:
        quota, made, tries = round(N_SAFE * share), 0, 0
        while made < quota and tries < quota * 80:
            tries += 1
            tpl, lang = rng.choice(pool)
            made += add(fill(tpl, rng), "safe", "none", lang)

    df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "id", [f"syn_{i:04d}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    df = build()
    df.to_csv(SEED_FILE, index=False, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {SEED_FILE}")
    print(df.groupby(["label", "lang"]).size().unstack(fill_value=0))
    print(df[df.label == "scam"].scam_type.value_counts().to_string())
