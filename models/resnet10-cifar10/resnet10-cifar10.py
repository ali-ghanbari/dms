import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#os.environ['CUDA_VISIBLE_DEVICES'] = '1'

from keras.layers import Conv2D, BatchNormalization, ReLU, Dense, Dropout, Add, Input, GlobalAveragePooling2D # noqa
from keras.models import Model # noqa
from keras.datasets import cifar10 # noqa
from keras.utils import to_categorical # noqa
import numpy as np # noqa


def residual_block(y, filters, kernel_size=3, stride=1):
    shortcut = y
    y = Conv2D(filters, kernel_size=kernel_size, strides=stride, padding="same")(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)
    y = Conv2D(filters, kernel_size=kernel_size, strides=1, padding="same")(y)
    y = BatchNormalization()(y)
    if stride != 1:
        shortcut = Conv2D(filters, kernel_size=1, strides=stride)(shortcut)
        shortcut = BatchNormalization()(shortcut)
    y = Add()([y, shortcut])
    y = ReLU()(y)
    return y


if __name__ == '__main__':
    num_classes = 10

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train, y_test = to_categorical(y_train, num_classes), to_categorical(y_test, num_classes)

    inputs = Input(shape=(32, 32, 3))
    x = Conv2D(64, kernel_size=3, strides=1, padding="same")(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 256, stride=2)
    x = residual_block(x, 512, stride=2)
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs, outputs)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(x_train, y_train,
                        batch_size=64,
                        validation_data=(x_test, y_test),
                        epochs=100)

    with open('model-info.csv', 'w') as param_file:
        param_file.write('#Parameters,#Train,#Test,#Classes,Test Accuracy\n')
        param_file.write('%d,%d,%d,%d,%f\n' % (model.count_params(),
                                               len(x_train),
                                               len(x_test),
                                               num_classes,
                                               model.evaluate(x_test, y_test, verbose=0)[1]))
    model.save('resnet10-cifar10.keras')
    np.save('test_inputs.npy', x_test)
    np.save('test_outputs.npy', np.argmax(y_test, axis=1))
