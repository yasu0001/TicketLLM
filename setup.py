import copy
import os
import re

import setuptools
from setuptools import setup

install_requires = [
    'llm-foundry @ git+https://github.com/yasu0001/llm-foundry.git#egg=llm-foundry',
]

extra_deps = {}

extra_deps['dev'] = [
    'pytest>=7.2.1,<8',
]

extra_deps['te'] = [
    'transformer_engine @ git+https://github.com/NVIDIA/TransformerEngine.git@stable#egg=transformer_engine',
]

setup(
    name='slt-llm',
    version='0.1.0',
    packages=setuptools.find_packages(include=['slt_llm', 'slt_llm.*']),
    install_requires=install_requires,
    # dependency_links=dependency_links,
    extras_require=extra_deps,
)