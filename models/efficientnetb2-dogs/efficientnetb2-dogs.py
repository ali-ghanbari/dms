import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from keras.layers import Dropout, Dense, Input, GlobalAveragePooling2D, BatchNormalization, RandomFlip, RandomRotation, RandomZoom, RandomContrast # noqa
from keras.models import Model, Sequential # noqa
from keras.datasets import cifar100 # noqa
from keras.utils import to_categorical # noqa
from keras.applications import EfficientNetB2 # noqa
from keras.optimizers import Adam # noqa
import tensorflow_datasets as tfds # noqa
import tensorflow as tf # noqa
import numpy as np # noqa


if __name__ == '__main__':
    num_classes = 120
    input_shape = (224, 224, 3)
    dataset, dataset_info = tfds.load('stanford_dogs',
                                      as_supervised=True,
                                      with_info=True,
                                      split=['train', 'test'])
    train_data, test_data = dataset
    x_train, y_train = [], []
    for image, label in train_data:
        x_train.append(tf.image.resize(image, (224, 224)).numpy())
        y_train.append(label.numpy())
    x_test, y_test = [], []
    for image, label in test_data:
        x_test.append(tf.image.resize(image, (224, 224)).numpy())
        y_test.append(label.numpy())
    x_train, y_train = np.array(x_train), np.array(y_train)
    x_test, y_test = np.array(x_test), np.array(y_test)
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train, y_test = to_categorical(y_train, num_classes), to_categorical(y_test, num_classes)

    data_augmentation = Sequential()
    data_augmentation.add(RandomFlip('horizontal'))
    data_augmentation.add(RandomRotation(0.1))
    data_augmentation.add(RandomZoom(0.1))
    data_augmentation.add(RandomContrast(0.1))
    
    base_model = EfficientNetB2(input_shape=input_shape, weights='imagenet', include_top=False)
    base_model.trainable = False
    inputs = Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs, outputs)

    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=100, batch_size=64)
    base_model.trainable = True
    model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=500, batch_size=64)

    with open('model-info.csv', 'w') as param_file:
        param_file.write('#Parameters,#Train,#Test,#Classes,Test Accuracy\n')
        param_file.write('%d,%d,%d,%d,%f\n' % (model.count_params(),
                                               len(x_train),
                                               len(x_test),
                                               num_classes,
                                               model.evaluate(x_test, y_test, verbose=0)[1]))
    model.save('efficientnetb2-dogs.keras')
    np.save('test_inputs.npy', x_test)
    np.save('test_outputs.npy', np.argmax(y_test, axis=1))
    
