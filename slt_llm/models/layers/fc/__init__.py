from .bitslt import BitSLTLinear, BitSLTLinearWNorm
from .bitsltwanda import BitSLTWandaLinearTE, BitSLTWandaLinearRSMNormTE, BitSLTLinearWandaWNorm
from .bitnet import BitLinear, BitLinearWNorm
from .slt import SLTLinearWNorm, SLTLinearWNorm30, SLTLinearWNorm50, SLTLinearWNorm70, SLTLinearWNorm90, SLTLinear30, SLTLinear50, SLTLinear70, SLTLinear90
from .linear import ModifiedLinear
from .quant import OddQuantMeanLinear, OddQuantMaxLinear, SLTQuantMeanLinear, SLTQuantMaxLinear, OddQuantMeanGroupLinear, SLTQuantMeanGroupLinear
from .slt import MSupLinear50_3, MSupLinear50_7, MSupLinearWNorm50_3, MSupLinearWNorm50_7

from llmfoundry.layers_registry import fcs
from functools import partial

fcs.register('sltlinearwnorm0.5', func=SLTLinearWNorm50)
fcs.register('sltlinearwnorm0.7', func=SLTLinearWNorm70)
fcs.register('sltlinearwnorm0.9', func=SLTLinearWNorm90)
fcs.register('sltlinearwnorm0.3', func=SLTLinearWNorm30)
fcs.register('sltlinear0.5', func=SLTLinear50)
fcs.register('sltlinear0.7', func=SLTLinear70)
fcs.register('sltlinear0.9', func=SLTLinear90)
fcs.register('sltlinear0.3', func=SLTLinear30)
fcs.register('modifiedlinear', func=ModifiedLinear)

fcs.register('oddquantmaxlinear', func=OddQuantMaxLinear)
fcs.register('oddquantmeanlinear', func=OddQuantMeanLinear)
fcs.register('sltquantmaxlinear', func=SLTQuantMaxLinear)
fcs.register('sltquantmeanlinear', func=SLTQuantMeanLinear)
fcs.register('oddquantmeangrouplinear', func=OddQuantMeanGroupLinear)
fcs.register('sltquantmeangrouplinear', func=SLTQuantMeanGroupLinear)

fcs.register('msuplinear50_3', func=MSupLinear50_3)
fcs.register('msuplinear50_7', func=MSupLinear50_7)
fcs.register('msuplinearwnorm50_3', func=MSupLinearWNorm50_3)
fcs.register('msuplinearwnorm50_7', func=MSupLinearWNorm50_7)

try:
    import transformer_engine.pytorch as te
    from slt_llm.models.layers.fc.bitslt import (
        BitSLTLinearTE,
        BitSLTLinearS0_1TE,
        BitSLTLinearS1_5TE,
        BitSLTLinearS2TE,
        BitSLTLinearS3TE,
        BitSLTLinearRMSNormTE ,
        BitSLTLinearS0_1RMSNormTE,
        BitSLTLinearS1_5RMSNormTE,
        BitSLTLinearS2RMSNormTE,
        BitSLTLinearS3RMSNormTE,
        
        BitSLTLinear2TE,
        BitSLTLinear2RMSNormTE,
        BitSLTLinear2S0_1TE,
        BitSLTLinear2S1_5TE,
        BitSLTLinear2S2TE,
        BitSLTLinear2S3TE,
        BitSLTLinear2S0_1RMSNormTE,
        BitSLTLinear2S1_5RMSNormTE,
        BitSLTLinear2S2RMSNormTE,
        BitSLTLinear2S3RMSNormTE,
        
        BitSLTLinear3TE,
        BitSLTLinear3RMSNormTE,
        BitSLTLinear3S0_1TE,
        BitSLTLinear3S1_5TE,
        BitSLTLinear3S2TE,
        BitSLTLinear3S3TE,
        BitSLTLinear3S0_1RMSNormTE,
        BitSLTLinear3S1_5RMSNormTE,
        BitSLTLinear3S2RMSNormTE,
        BitSLTLinear3S3RMSNormTE,
    )

    fcs.register('bitsltlinearwnormte', func=BitSLTLinearTE)
    fcs.register('bitsltlinearrmsnormte', func=BitSLTLinearRMSNormTE)
    fcs.register('bitsltlinears0.1te', func=BitSLTLinearS0_1TE)
    fcs.register('bitsltlinears1.5te', func=BitSLTLinearS1_5TE)
    fcs.register('bitsltlinears2te', func=BitSLTLinearS2TE)
    fcs.register('bitsltlinears3te', func=BitSLTLinearS3TE)
    fcs.register('bitsltlinears0.1rmsnormte', func=BitSLTLinearS0_1RMSNormTE)
    fcs.register('bitsltlinears1.5rmsnormte', func=BitSLTLinearS1_5RMSNormTE)
    fcs.register('bitsltlinears2rmsnormte', func=BitSLTLinearS2RMSNormTE)
    fcs.register('bitsltlinears3rmsnormte', func=BitSLTLinearS3RMSNormTE)

    
    fcs.register('bitsltlinear2te', func=BitSLTLinear2TE)
    fcs.register('bitsltlinear2rmsnormte', func=BitSLTLinear2RMSNormTE)
    fcs.register('bitsltlinear2s0.1te', func=BitSLTLinear2S0_1TE)
    fcs.register('bitsltlinear2s1.5te', func=BitSLTLinear2S1_5TE)
    fcs.register('bitsltlinear2s2te', func=BitSLTLinear2S2TE)
    fcs.register('bitsltlinear2s3te', func=BitSLTLinear2S3TE)
    fcs.register('bitsltlinear2s0.1rmsnormte', func=BitSLTLinear2S0_1RMSNormTE)
    fcs.register('bitsltlinear2s1.5rmsnormte', func=BitSLTLinear2S1_5RMSNormTE)
    fcs.register('bitsltlinear2s2rmsnormte', func=BitSLTLinear2S2RMSNormTE)
    fcs.register('bitsltlinear2s3rmsnormte', func=BitSLTLinear2S3RMSNormTE)
    
    fcs.register('bitsltlinear3te', func=BitSLTLinear3TE)
    fcs.register('bitsltlinear3rmsnormte', func=BitSLTLinear3RMSNormTE)
    fcs.register('bitsltlinear3s0.1te', func=BitSLTLinear3S0_1TE)
    fcs.register('bitsltlinear3s1.5te', func=BitSLTLinear3S1_5TE)
    fcs.register('bitsltlinear3s2te', func=BitSLTLinear3S2TE)
    fcs.register('bitsltlinear3s3te', func=BitSLTLinear3S3TE)
    fcs.register('bitsltlinear3s0.1rmsnormte', func=BitSLTLinear3S0_1RMSNormTE)
    fcs.register('bitsltlinear3s1.5rmsnormte', func=BitSLTLinear3S1_5RMSNormTE)
    fcs.register('bitsltlinear3s2rmsnormte', func=BitSLTLinear3S2RMSNormTE)
    fcs.register('bitsltlinear3s3rmsnormte', func=BitSLTLinear3S3RMSNormTE)

# For fixedthreshold baselines
    from slt_llm.models.layers.fc.bitslt import (
        MinMaxSLTLinearRMSNormTE,
        MinMaxSLTLinearTE,
        FixedTHSLTLinearRMSNormTE,
        FixedTHSLTLinearTE,
        FixedTHSLTLinear00025RMSNormTE, FixedTHSLTLinear00025TE, FixedTHSLTLinear0005RMSNormTE, FixedTHSLTLinear0005TE,
        FixedTHSLTLinear002RMSNormTE, FixedTHSLTLinear002TE, FixedTHSLTLinear004RMSNormTE, FixedTHSLTLinear004TE,
        FixedTHSLTLinear008RMSNormTE, FixedTHSLTLinear008TE, FixedTHSLTLinear016RMSNormTE,FixedTHSLTLinear016TE
    )

    fcs.register('minmaxsltlinearrmsnormte', func=MinMaxSLTLinearRMSNormTE)
    fcs.register('minmaxsltlinearte', func=MinMaxSLTLinearTE)
    fcs.register('fixedthsltlinearrmsnormte', func=FixedTHSLTLinearRMSNormTE)
    fcs.register('fixedthsltlinearte', func=FixedTHSLTLinearTE)
    fcs.register('fixedthsltlinear00025rmsnormte', func=FixedTHSLTLinear00025RMSNormTE)
    fcs.register('fixedthsltlinear00025te', func=FixedTHSLTLinear00025TE)
    fcs.register('fixedthsltlinear0005rmsnormte', func=FixedTHSLTLinear0005RMSNormTE)
    fcs.register('fixedthsltlinear0005te', func=FixedTHSLTLinear0005TE)
    fcs.register('fixedthsltlinear002rmsnormte', func=FixedTHSLTLinear002RMSNormTE)
    fcs.register('fixedthsltlinear002te', func=FixedTHSLTLinear002TE)
    fcs.register('fixedthsltlinear004rmsnormte', func=FixedTHSLTLinear004RMSNormTE)
    fcs.register('fixedthsltlinear004te', func=FixedTHSLTLinear004TE)
    fcs.register('fixedthsltlinear008rmsnormte', func=FixedTHSLTLinear008RMSNormTE)
    fcs.register('fixedthsltlinear008te', func=FixedTHSLTLinear008TE)
    fcs.register('fixedthsltlinear016rmsnormte', func=FixedTHSLTLinear016RMSNormTE)
    fcs.register('fixedthsltlinear016te', func=FixedTHSLTLinear016TE)


# BitNet baseline
    from slt_llm.models.layers.fc.bitnet import(
        BitLinearTE,
        BitLinearRMSNormTE,
    )
    
    fcs.register('bitlinearte', func=BitLinearTE)
    fcs.register('bitlinearrmsnormte', func=BitLinearRMSNormTE)

except:
    pass