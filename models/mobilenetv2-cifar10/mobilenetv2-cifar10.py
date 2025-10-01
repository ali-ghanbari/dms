import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#os.environ['CUDA_VISIBLE_DEVICES'] = '0'

from keras.layers import Conv2D, BatchNormalization, ReLU, Dense, Input, GlobalAveragePooling2D # noqa
from keras.models import Model # noqa
from keras.datasets import cifar10 # noqa
from keras.utils import to_categorical # noqa
import numpy as np # noqa


def depthwise_separable_conv(y, filters, kernel_size=3, stride=1):
    y = Conv2D(filters, kernel_size=1, padding='same', strides=stride)(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)
    y = Conv2D(filters, kernel_size=kernel_size, padding='same', strides=stride, groups=filters)(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)
    return y


if __name__ == '__main__':
    num_classes = 10

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train, y_test = to_categorical(y_train, num_classes), to_categorical(y_test, num_classes)

    inputs = Input(shape=(32, 32, 3))
    x = Conv2D(32, kernel_size=3, strides=2, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = depthwise_separable_conv(x, 64, kernel_size=3)
    for f, s in [(128, 2), (128, 1), (256, 2), (256, 1), (512, 2)]:
        x = depthwise_separable_conv(x, f, stride=s)
    x = GlobalAveragePooling2D()(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs, outputs)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train,
              validation_data=(x_test, y_test),
              epochs=100)
    
    with open('model-info.csv', 'w') as param_file:
        param_file.write('#Parameters,#Train,#Test,#Classes,Test Accuracy\n')
        param_file.write('%d,%d,%d,%d,%f\n' % (model.count_params(),
                                               len(x_train),
                                               len(x_test),
                                               num_classes,
                                               model.evaluate(x_test, y_test, verbose=0)[1]))
    model.save('mobilenetv2-cifar10.keras')
    np.save('test_inputs.npy', x_test)
    np.save('test_outputs.npy', np.argmax(y_test, axis=1))
