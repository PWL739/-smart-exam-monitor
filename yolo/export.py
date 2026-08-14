import os
import sys
from pathlib import Path

import pandas as pd


class export_formats:
    def __init__(self):
        self.formats = [
            ['PyTorch', '-', '.pt', True],
            ['TorchScript', 'torchscript', '.torchscript', True],
            ['ONNX', 'onnx', '.onnx', True],
            ['OpenVINO', 'openvino', '_openvino_model', True],
            ['TensorRT', 'engine', '.engine', True],
            ['CoreML', 'coreml', '.mlpackage', True],
            ['TensorFlow SavedModel', 'saved_model', '_saved_model', True],
            ['TensorFlow GraphDef', 'pb', '.pb', True],
            ['TensorFlow Lite', 'tflite', '.tflite', True],
            ['TensorFlow Edge TPU', 'edgetpu', '_edgetpu.tflite', False],
            ['TensorFlow.js', 'tfjs', '_web_model', False],
            ['PaddlePaddle', 'paddle', '_paddle_model', True],
        ]
        df = pd.DataFrame(self.formats, columns=['Format', 'Argument', 'Suffix', 'CPU'])
        self.Suffix = df['Suffix']
