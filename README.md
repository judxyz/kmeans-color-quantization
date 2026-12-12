# image-color-quantization

**Project motivation:** This project implements kmeans algorithm for image color quantization, reducing the number of colors in an image to K while preserving its overall visual appearance. This is useful in situations like hardware limitations on devices with support for limited number of colors, image compression, or artistic/visual effect. Kmeans is also very parallelizable. 


### How to run:
Install the OpenCV Windows .exe from https://opencv.org/releases/ to use OpenCV with MSVC and CMake

Then run,
```
# Build w/out OpenMP
cmake -B build -DUSE_OPENMP=OFF
cmake --build build

# Build w/ OpenMP
cmake -B build -DUSE_OPENMP=OFF
cmake --build build

# Run
.\build\Debug\color_quantization.exe <full_path_to_image> <K> <num_iterations>
```

And update `option(USE_OPENMP "Build with OpenMP" [ON/OFF])` in CMakeLists.txt


### Example images:
K = 5 
#### `image.jpeg`
Before:

![alt text](images/image.jpeg)

After:

![alt text](images/after_image.jpeg)

#### `image2.jpg`

Before:

![alt text](images/image2.jpg)

After:

![alt text](images/after_image2.jpg)


### Benchmarks
This was the running time (benchmarked with chrono time library):

`image.jpeg`: 306364 total pixels, K = 5, iterations = 5, running with 12 cores --> for median time, the program achieved a speedup of 4.00x over normal, and 4.58x over cv2.kmeans()
* Running parallelized `b_openmp_kmeans.cpp` on `image.jpeg` 20 times: 
    * Best time (in ms): 227
    * Median time (in ms): 239
    * Mean time (in ms): 243.5
* Running normal `b_openmp_kmeans.cpp` on `image.jpeg` 20 times:
    * Best time (in ms): 893
    * Median time (in ms): 957
    * Mean time (in ms): 970.55
* Using OpenCV's cv2.kmeans() function `cv2.cpp` 20 times: 
    * Best time (in ms): 953
    * Median time (in ms): 1094
    * Mean time (in ms): 1151.9

`image2.jpg`: 634880 total pixels, K = 5, iterations = 5, running with 12 cores --> for median time, the program achieved a speedup of 4.10x over normal, and 5.14x over cv2.kmeans()
* Running parallelized `b_openmp_kmeans.cpp` on `image2.jpg` 20 times (in ms):
    * Best time (in ms): 473
    * Median time (in ms): 491
    * Mean time (in ms): 505.65
* Running normal `b_openmp_kmeans.cpp` on `image.jpg` 20 times (in ms):
    * Best time (in ms): 1804
    * Median time (in ms): 2015
    * Mean time (in ms): 2016.75
* Using OpenCV's cv2.kmeans() function `cv2.cpp` 20 times:
    * Best time (in ms): 2190
    * Median time (in ms): 2526
    * Mean time (in ms): 2699.4

### Larger image
I hypothesized a larger image would allow for more speedup and decrease the impact of having to allocate threads and overhead when using OpenMP


`4k_image.jpg`
14897670 total pixels, averaged over 5 trials, iterations = 5, k = 5

With OpenMP:
* Best time (in ms): 10432
* Median time (in ms): 12031
* Mean time (in ms): 11922.6

Without:
* Best time (in ms): 48766
* Median time (in ms): 54415
* Mean time (in ms): 60450.4

54415/12031 = 4.5x speedup for median time

### increased K = 12
`image.jpeg` with iterations =5, k =12

With OpenMP:
* Best time (in ms): 481
* Median time (in ms): 488
* Mean time (in ms): 487.2

Without:
* Best time (in ms): 2234
* Median time (in ms): 2281
* Mean time (in ms): 2276.2

2281/488 = 4.67x speedup, which is a big differnce from the 4.00x difference above.


### References + Credits
https://stackoverflow.com/questions/49710006/fast-color-quantization-in-opencv

https://github.com/Aftaab99/ImageColorQuantization/blob/master/KMeansCompressv2.cc

https://arxiv.org/abs/2405.12052

https://www.krtk.app/blog/06-openmp-kmeans
