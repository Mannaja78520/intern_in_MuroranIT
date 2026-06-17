from roboflow import Roboflow
rf = Roboflow(api_key="RV66efGRV1dBEXPMeWFX")
project = rf.workspace("i-a").project("cable-segmentation-owt2j")
version = project.version(1)
dataset = version.download("png-mask-semantic")
                