from paths108 import *
import statistics as st,subprocess
def main():
 s=read(D/"SOURCE108.json")
 for p,h in s["files"].items():assert sha(p)==h,p
 for k,h in s["original_blobs"].items():assert hashlib.sha256(subprocess.check_output(["git","show",k],cwd=ROOT)).hexdigest()==h
 z=read(P107/"REVIEW107.json")["rapfi"]["pairs"];assert len(z)==4
 vals=[x["total_delta"] for x in z]
 loo={str(i):st.mean(x["total_delta"] for x in z if x["family"]!=i) for i in (0,1)}
 w=read(D/"MATHHARNESS108.json");assert w["bank"]==read(P107/"MATHHARNESS107.json")["bank"]
 write(D/"INTAKE108.json",dict(files=len(s["files"]),original_blobs=len(s["original_blobs"]),historical_rapfi_total=sum(vals),historical_rapfi_leave_family_out=loo,bank=w["bank"],scope="Historical full-policy differences are motivation, NOT single-intervention training labels."))
 print(read(D/"INTAKE108.json"),flush=True)
if __name__=="__main__":main()
