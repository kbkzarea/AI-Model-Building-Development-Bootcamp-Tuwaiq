# From R-CNN to Faster R-CNN: three papers in five minutes

Object detection answers two questions: **what** is in the image, and **where** is it? These three papers built one idea step by step. Each one found the slowest part of the paper before it, and fixed it.

<img src="../images/09_rcnn_family_table.jpg" alt="Comparison of R-CNN, Fast R-CNN and Faster R-CNN" width="100%">

---

## 1. R-CNN (2013): use a CNN to find objects

**Paper:** Girshick, Donahue, Darrell, Malik. [arXiv:1311.2524](https://arxiv.org/abs/1311.2524)

**The problem:** CNNs were very good at naming an image, but detection was still using features designed by hand, and progress was slow.

**How it works**
1. Selective Search suggests about 2,000 boxes.
2. Every box is resized to 227 × 227.
3. A CNN runs on each box and gives 4,096 numbers.
4. SVMs decide what is inside, and the box is adjusted.

**Result:** 58.5% mAP on VOC 2007, against 33.7% for the earlier method (DPM).

**What was still wrong:** the CNN runs again for every box, about 13 s per image on a GPU (47 s with VGG16), and the CNN, the SVMs and the box adjustment are trained separately.

---

## 2. Fast R-CNN (2015): run the CNN once

**Paper:** Girshick. [arXiv:1504.08083](https://arxiv.org/abs/1504.08083)

**The problem:** why run the CNN 2,000 times when you could run it once?

**How it works**
1. The CNN runs once on the whole image and makes a feature map.
2. The Selective Search boxes are placed on that map.
3. RoI pooling turns each box into the same 7 × 7 size.
4. One network gives two answers: the class and a better box. No separate SVMs.

**Result (VGG16, VOC 2007)**

| | R-CNN | Fast R-CNN |
|---|---|---|
| Time per image, without suggesting boxes | 47 s | 0.32 s |
| Training time | 84 h | 9.5 h |
| mAP | 66.0% | 66.9% |

**What was still wrong:** the boxes still come from Selective Search, which takes about 1.5 s of the 1.8 s total.

---

## 3. Faster R-CNN (2015): the network suggests its own boxes

**Paper:** Ren, He, Girshick, Sun. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497)

**The problem:** Selective Search is slow, uses fixed rules and cannot learn.

**How it works**
1. The CNN runs once and makes a feature map.
2. A small network, the **RPN**, looks at the same map. At every spot it tries 9 starting boxes called **anchors** (3 sizes × 3 shapes).
3. For each anchor it asks: is there an object here, and how should the box move?
4. The best 300 boxes go to Fast R-CNN, which names the objects and adjusts the boxes.

**Result (VGG16)**

| | Fast R-CNN | Faster R-CNN |
|---|---|---|
| Suggesting boxes | 1,510 ms | **10 ms** |
| Total time per image | 1,830 ms | **198 ms** |
| VOC 2007 mAP | 70.0% | **73.2%** |
| VOC 2012 mAP | 68.4% | **70.4%** |
| COCO mAP at 0.5 | 39.3% | **42.1%** |

**What is still hard:** 5 images per second is not smooth video, and the feature map has one spot for every 16 pixels, so small objects are harder to find.

---

## Why we used it for pills

A small crack matters more than speed here, and one photo can have many pills. That is where Faster R-CNN fits: several objects, and accuracy before speed.

There is also a [one-page summary of the main paper (PDF)](Faster_RCNN_One_Page_Summary.pdf).
