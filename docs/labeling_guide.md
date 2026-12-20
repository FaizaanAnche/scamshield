# Labeling guide for the Hinglish dataset

Goal: 300 or more real messages for the first demo (aim for 1,000 in Phase 1, 2,000-3,000 in Phase 2).
Save them as `data/collected_hinglish.csv` (copy `data/collected_hinglish_template.csv`).

## Columns
| column | values |
|---|---|
| `text` | the message, exactly as received (anonymized, see below) |
| `label` | `safe`, `spam` or `scam` |
| `scam_type` | only for `scam`: `kyc`, `lottery`, `job`, `loan`, `delivery`, `otp_phishing`, `investment`, `utility`, `impersonation`. Use `none` for safe and spam |
| `lang` | `hinglish` (Hindi written in English letters, alone or mixed with English) or `english` |

## Label definitions
- **safe**: a genuine message. Includes friends and family chat, work and college notices, and genuine bank or delivery alerts (debit alerts, genuine OTPs, bank reminders that tell you NOT to share OTPs).
- **spam**: unwanted but not deceptive: promotions, sales, coaching ads, recharge offers. Nobody is trying to steal money or data.
- **scam**: tries to deceive you into paying, sharing an OTP/PIN/details, clicking a phishing link, or calling a fraudster (fake KYC, lottery, job and loan fees, fake delivery fees, investment promises, fake officials).

Hard cases (important, collect these on purpose):
- A genuine bank alert that contains words like OTP, account, blocked, KYC: **safe**.
- A message from a bank telling you to visit a branch for KYC and never share links: **safe**.
- A "limited offer" from a shop with no request for money or details: **spam**.
- Any message asking for an OTP, PIN or CVV, or asking you to pay a "fee" to receive money or a job: **scam**.

## Collecting safely
- Use messages from your own phones' spam folders, your family and friends who agree to share, and public scam-report posts. Check each website's terms before copying content.
- Never include real personal data. Before saving, replace phone numbers with random 10-digit numbers, names with common names, and delete account, card, Aadhaar and PAN numbers.
- Do not collect private chats without the other person's consent.
- Include genuine (safe) messages too, in Hinglish. A dataset of only scams teaches the model "Hinglish = scam".

## Making the labels trustworthy
1. Both of you label the same 100 messages independently.
2. Compute agreement:
   ```python
   from sklearn.metrics import cohen_kappa_score
   print(cohen_kappa_score(labels_a, labels_b))   # aim for 0.8 or higher
   ```
3. Discuss every disagreement, update this guide, then split the remaining messages between you.

## Suggested mix for the first 300 messages
100 scam (spread across at least 5 scam types), 60 spam, 140 safe (at least 40 of them genuine bank/delivery/service alerts).
