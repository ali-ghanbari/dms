# Using Fourier Analysis and Mutant Clustering to Accelerate DNN Mutation Testing (Replication Package)

This repository contains all the data and code to replicate our experiments.
The following is the general structure of the repository.
```text
.
├── measurements
│   ├── rq1
│   ├── rq2
│   └── rq3
├── models
│   ├── datasets
│   ├── efficientnetb2-cifar100
│   ├── efficientnetb2-dogs
│   ├── fcnn-emnist
│   ├── fcnn-fmnist
│   ├── fcnn-kmnist
│   ├── fcnn-mnist
│   ├── lenet5-emnist
│   ├── lenet5-kmnist
│   ├── mobilenetv2-caltech101
│   ├── mobilenetv2-cifar10
│   ├── resnet10-caltech101
│   ├── resnet10-cifar10
│   ├── rnn-imdb
│   └── rnn-reuters
├── README.md
└── src
    ├── baseline-approaches
    ├── clustering.py
    ├── lib
    ├── main.py
    ├── mutation_consumer.py
    ├── mutation-generator
    ├── mutation.py
    ├── mutation_source.py
    ├── mutation_tester.py
    └── requirements.txt
```

In summary, the folder `measurements` contains all the raw data for RQ1-3.
The folder `rq1` further contains sub-folder `monotonicity-plots` which contains plots for the data.
Within each sub-folder under `measurements/rq1/fcnn-*/run-*` there is a folder named `alt` which contains our measurements of `killingLabels` set size as defined in Section II.A.
The README under `measurements/rq1` contains details about statistical analysis of these masurements.
The folder also contains `distribution.pdf` which plots distribution of mutation score error vs. mutant reduction rates, as discussed in the paper in RQ1.
The folder `models` contains all the DNN models used in the experiemtns.
The folder `datasets` under the folder `models` contains the files for Extended MNIST and Kuzushiji MNIST datasets, as described in the paper.
The dataset [Caltech-101](https://data.caltech.edu/records/mzrjq-6wc02) did not fit in the repository, so we have prepared a script for its download.
To download this dataset, simply navigate to the `datasets` folder and run the script `download-caltech-101-dataset` and it will download and decompress the dataset for you (not that the script assumes that your Linux has `wget` and `unzip` commands installed--for other operating systems, you can just download the dataset and decompress it manually).
Each folder under `models` belongs to a model, whose name has the format `[model architecture]-[dataset]`.
Lastly, the folder `src` contains the source code of DM\#.

Within `src` folder, the folder `lib` contains a compiled version of modified [Graph Mining](https://github.com/google/graph-mining) library.
This version is built under a 64-bit Ubuntu Linux.
To build the libary for a different operating system, download the original repository from `https://github.com/google/graph-mining` and patch it using the file `graph-mining.patch`.
After patching, our changes shall be applied and you can build the project using the command `bazel build //examples:quickstart` (we observed that macOS users for the newer versions of the OS need to pass an extra flag to the build system: `--macos_minimum_os=14`).

The folder `mutation-generator`, under `src` is the mutation generator used in our experiments.
The mutators used in this mutation generation engine has been borrowed from [DeepMutation](https://sites.google.com/view/deepmutationpp/home) by Ma et al.

The folder `baseline-approaches` contains the source code for random mutant selection, boundary sample selection, and random sample selection approaches.

As explained in the paper, DM\# is written using Python 3.9 and its dependencies can be found in the file `requirements.txt` under the `src` folder.
