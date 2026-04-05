"""Full integration test with URL heuristic scoring."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qshield.aggregator import aggregate
from qshield.url_heuristic import score_url_heuristic

urls = [
    ("MALICIOUS", "http://paypal-account-verification-secure-login-update.xyz/signin/auth/confirm-identity"),
    ("MALICIOUS", "http://amazon-verify-account.xyz/login"),
    ("MALICIOUS", "http://microsoft-secure-alert.tk/update"),
    ("MALICIOUS", "http://apple-id-verification.club/confirm"),
    ("MALICIOUS", "http://netflix-billing-update.online/payment"),
    ("MALICIOUS", "http://google-account-suspended.ga/restore"),
    ("BENIGN",    "https://www.google.com"),
    ("BENIGN",    "https://github.com"),
    ("BENIGN",    "https://en.wikipedia.org"),
]

print(f"{'Expected':10s} {'Heur':5s} {'Score':6s} {'Class':10s} URL")
print("-" * 100)

for expected, u in urls:
    h = score_url_heuristic(u)
    agg = aggregate(ml_score=0.99, url_heuristic_score=h, url=u)
    print(f"{expected:10s} {h:.2f}  {agg['total_score']:3d}     {agg['classification']:10s} {u[:65]}")
