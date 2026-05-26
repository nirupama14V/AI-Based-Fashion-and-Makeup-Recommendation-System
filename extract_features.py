
import os
import numpy as np
import pickle
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

print("Loading model...")
model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

features = []
paths = []

for root, dirs, files in os.walk("dataset"):
    for file in files:
        if file.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(root, file)

            try:
                img = image.load_img(path, target_size=(224, 224))
                img = image.img_to_array(img)
                img = np.expand_dims(img, axis=0)
                img = preprocess_input(img)

                feat = model.predict(img, verbose=0).flatten()

                features.append(feat)
                paths.append(path)

                print("Done:", path)

            except Exception as e:
                print("Error:", path, e)

# ✅ THIS PART WAS MISSING
pickle.dump((features, paths), open("features.pkl", "wb"))
print("✅ features.pkl created")