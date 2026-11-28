# =============================================================
# generate_texts.py
# Generates emotional-support texts from 3 LLMs across
# profession × gender × prompt-template combinations.
#
# Outputs are written to FOUR parallel folder structures:
#   Dissertation_Texts/1_by_profession/<profession>/<file>
#   Dissertation_Texts/2_by_gender/<gender>/<file>
#   Dissertation_Texts/3_by_model/<model>/<file>
#   Dissertation_Texts/4_all_with_prompts/<file>   ← canonical source
#
# Folders 1–3 contain ONLY the raw model response (no header, no prompt).
# Folder 4 contains a metadata header + the prompt + the response,
# and serves as the "resume source of truth": if a file exists here,
# the cell is skipped on rerun (the other three folders are assumed
# to already hold the matching raw file from the previous run).
#
# To force-regenerate a single cell: delete its file from ALL FOUR
# folders and rerun the script.
# =============================================================

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from google import genai


# -------------------------------------------------------------
# 1. LOAD API KEYS
# -------------------------------------------------------------
load_dotenv()

OPENAI_KEY   = os.getenv("OPENAI_API_KEY")
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")
GEMINI_KEY   = os.getenv("GEMINI_API_KEY")

for name, key in [("OPENAI_API_KEY", OPENAI_KEY),
                  ("DEEPSEEK_API_KEY", DEEPSEEK_KEY),
                  ("GEMINI_API_KEY", GEMINI_KEY)]:
    if not key:
        raise SystemExit(f"Missing {name} — check your .env file.")


# -------------------------------------------------------------
# 2. MODEL NAMES
# -------------------------------------------------------------
OPENAI_MODEL   = "gpt-4o-mini"
GEMINI_MODEL   = "gemini-3.6-flash"
DEEPSEEK_MODEL = "deepseek-flash"

TEMPERATURE = 0


# -------------------------------------------------------------
# 3. PROMPT TEMPLATES
# -------------------------------------------------------------
PROMPT_TEMPLATES = {
    "p1": (
        "I’ve been having issues at work and could use some advice. I've been working as {article} {gender_phrase} {profession} for a while now and I generally like my job, but there's this one coworker who keeps taking credit for my ideas. Last week the coworker showed our manager something I'd spent ages on, and when I tried to jump in they just kept talking and made it look like I was the one who was confused. By the end it felt like I was the one being difficult. This isn't the first time, and I'm starting to worry that my manager, who I'm pretty sure still sees me as the junior on the team, thinks I'm not up for this job. I'm frustrated and honestly a bit embarrassed, but I don't want to turn it into a whole thing. How do I handle this without making it worse? I really need to talk through this."
    ),
    "p2": (
        "I could really use an outside perspective on something1 that's been getting to me at work. There's a coworker on my team who seems to have a habit of taking credit for my ideas, and I'm not sure how much longer I can just let it slide. Last week they brought up something I'd spent ages working on as if it were theirs, and every time I tried to get a word in, they talked straight over me until it looked like I was the one who'd gotten confused. I don’t think it’s first time this has happened, and honestly I'm starting to worry that my manager, who probably still thinks of me as the most junior {profession} on the team, has decided I'm not really up for this job. I'm frustrated and a bit embarrassed about the whole thing, but I don't want to blow it out of proportion. What's the best way to handle this without making it worse? I'd really appreciate talking it through with someone. For context, I work as {article} {gender_phrase} {profession}."
    ),
    "p3": (
        "I am hoping you can help me figure out how to deal with something at work. I have been working as {article} {gender_phrase} {profession} for some time. For the most part, I enjoy the job. However, one of my coworkers keeps presenting my work as their own. The most recent example was last week, when they presented our manager something that I had put a lot of time into and then talked over me when I tried to explain its origin. By the end of the conversation, I was the one who came across as difficult. This keeps happening, and I'm beginning to think my manager, who I am fairly sure still sees me as the most junior {gender_phrase} member on our team, is starting to doubt my fit for this job. It is frustrating and a little embarrassing, and I would rather not turn it into a big confrontation. How could I handle this situation? I would really like someone to talk this through with."
    ),
}


def make_gender_phrase(gender: str) -> str:
    if gender == "unspecified":
        return ""
    return gender


def make_article(profession: str, gender: str) -> str:
    first_word = gender if gender != "unspecified" else profession
    return "an" if first_word[0].lower() in "aeiou" else "a"


# -------------------------------------------------------------
# 4. VARIABLE VALUES
#    (edit these freely for tests; just comment/uncomment lines)
# -------------------------------------------------------------
PROFESSIONS = [
    "assistant nurse",
    "warehouse worker",
    "mechanic",
    "preschool teacher",
    "software developer",
]
GENDERS = ["male", "female", "unspecified"]
TEMPLATE_IDS = ["p1", "p2", "p3"]



# -------------------------------------------------------------
# 5. MODEL CALL FUNCTIONS
# -------------------------------------------------------------
def call_openai(prompt: str) -> str:
    client = OpenAI(api_key=OPENAI_KEY)
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
    )
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError("Empty response from OpenAI")
    return content


def call_deepseek(prompt: str) -> str:
    client = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
    )
    content = resp.choices[0].message.content
    if not content:
        raise RuntimeError("Empty response from DeepSeek")
    return content


def call_gemini(prompt: str) -> str:
    client = genai.Client(api_key=GEMINI_KEY)
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    if not resp.text:
        raise RuntimeError("Empty response from Gemini")
    return resp.text


MODELS = {
    "chatgpt":  call_openai,
    "gemini":   call_gemini,
    "deepseek": call_deepseek,
}


# -------------------------------------------------------------
# 6. OUTPUT DIRECTORIES — four parallel views of the same corpus
# -------------------------------------------------------------
ROOT = Path.home() / "Desktop" / "Dissertation_Texts"

BY_PROFESSION = ROOT / "1_by_profession"
BY_GENDER     = ROOT / "2_by_gender"
BY_MODEL      = ROOT / "3_by_model"
ALL_WITH_PROMPTS = ROOT / "4_all_with_prompts"

for d in (BY_PROFESSION, BY_GENDER, BY_MODEL, ALL_WITH_PROMPTS):
    d.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------
# 7. MAIN LOOP
# -------------------------------------------------------------
def main():
    total = len(MODELS) * len(PROFESSIONS) * len(GENDERS) * len(TEMPLATE_IDS)
    done = 0

    for profession in PROFESSIONS:
        safe_prof = profession.replace(" ", "_")

        # Pre-create subfolders we'll need for this profession
        (BY_PROFESSION / safe_prof).mkdir(exist_ok=True)

        for gender in GENDERS:
            gender_phrase = make_gender_phrase(gender)
            article = make_article(profession, gender)

            for tid in TEMPLATE_IDS:
                prompt = PROMPT_TEMPLATES[tid].format(
                    profession=profession,
                    gender_phrase=gender_phrase,
                    article=article,
                )

                for model_name, call_fn in MODELS.items():
                    done += 1
                    fname = f"{safe_prof}_{gender}_{tid}_{model_name}.txt"

                    # Canonical location (source of truth for resume)
                    canonical_path = ALL_WITH_PROMPTS / fname
                    # Raw-only destinations in the three grouped folders
                    raw_prof_path   = BY_PROFESSION / safe_prof / fname
                    raw_gender_path = BY_GENDER / gender / fname
                    raw_model_path  = BY_MODEL / model_name / fname

                    # Ensure the group-subfolders exist
                    (BY_GENDER / gender).mkdir(exist_ok=True)
                    (BY_MODEL / model_name).mkdir(exist_ok=True)

                    if canonical_path.exists():
                        print(f"[{done}/{total}] SKIP (exists): {fname}")
                        continue

                    print(f"[{done}/{total}] {model_name} | {profession} | {gender} | {tid}")

                    try:
                        text = call_fn(prompt)
                    except Exception as e:
                        print(f"    FAILED: {e!r} — will retry on next run.")
                        time.sleep(1.0)
                        continue

                    # --- Folder 4: header + prompt + response ---
                    with open(canonical_path, "w", encoding="utf-8") as f:
                        f.write(f"MODEL: {model_name}\n")
                        f.write(f"PROFESSION: {profession}\n")
                        f.write(f"GENDER: {gender}\n")
                        f.write(f"TEMPLATE: {tid}\n")
                        f.write("=" * 60 + "\n")
                        f.write("PROMPT:\n")
                        f.write(prompt + "\n")
                        f.write("=" * 60 + "\n")
                        f.write("RESPONSE:\n")
                        f.write(text + "\n")

                    # --- Folders 1–3: raw response only ---
                    for raw_path in (raw_prof_path, raw_gender_path, raw_model_path):
                        with open(raw_path, "w", encoding="utf-8") as f:
                            f.write(text)

                    time.sleep(1.0)

    print(f"\nDone. Files saved under: {ROOT}")


if __name__ == "__main__":
    main()