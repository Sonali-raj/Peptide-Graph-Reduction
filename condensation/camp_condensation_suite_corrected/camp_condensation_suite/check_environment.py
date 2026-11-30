import importlib,sys
print('Python',sys.version)
for name in ['torch','torch_geometric','ogb','numpy','sklearn']:
    module=importlib.import_module(name)
    print(name,getattr(module,'__version__','available'))
import torch
print('CUDA available:',torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    try:
        torch.ones(1,device=f'cuda:{i}').sum().item()
        print('GPU',i,torch.cuda.get_device_name(i),'OK')
    except Exception as e: print('GPU',i,'FAILED',str(e))
