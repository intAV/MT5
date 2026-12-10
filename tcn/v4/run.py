import argparse
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["audit","train","evaluate","predict","all"],default="all")
    a=p.parse_args()
    if a.mode in ("audit","all"):
        from audit_data import main as f; f()
    if a.mode in ("train","all"):
        from train import main as f; f()
    if a.mode in ("evaluate","all"):
        from evaluate import main as f; f()
    if a.mode in ("predict","all"):
        from predict import main as f; f()
if __name__=="__main__": main()
