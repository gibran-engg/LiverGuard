Hepatitis ultrasound images, added by data/prep/06_add_hepatitis_ultrasound.py from
data/external/hepatitis_ultrasound.zip.

23 original images (300x225 JPEG, one web/teaching source, provenance not documented) plus augmented
copies made before training: 253 images in total. Each PNG is formatted exactly like the other
classes. An original and its copies always share one split (group_id H_<original>), so the test split never
contains a copy of a training image.

Caveats: all Hepatitis images come from one source with one image size, so a model can learn to recognise the
source instead of the disease; the test split holds only a few originals; and hepatitis is not reliably
visible on ultrasound. Treat Hepatitis ultrasound scores as exploratory.
