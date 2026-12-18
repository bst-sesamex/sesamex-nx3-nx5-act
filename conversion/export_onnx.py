import os,sys,torch,numpy as np,onnx
from act_net import *
W=os.environ["ACT_W"]; OUT=sys.argv[1]
m=build(W); orig=ActInfer(m).eval(); net=ActInferBF(m).eval()
torch.manual_seed(0)
img=torch.randn(1,3,480,640); st=torch.randn(1,14)
with torch.no_grad(): ref=orig(img,st); bf=net(img,st)
print("torch orig vs batch-first rewrite max diff",(ref-bf).abs().max().item())
torch.onnx.export(net,(img,st),OUT,opset_version=17,input_names=["image","state"],output_names=["action"],do_constant_folding=True,dynamo=False)
import onnxsim
ms,ok=onnxsim.simplify(onnx.load(OUT)); print("sim",ok)
onnx.save(ms,OUT); onnx.checker.check_model(OUT)
import onnxruntime as ort
s=ort.InferenceSession(OUT,providers=["CPUExecutionProvider"])
o=s.run(None,{"image":img.numpy(),"state":st.numpy()})[0]
print("ORT vs original torch max diff",np.abs(o-ref.numpy()).max())
