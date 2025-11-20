import io
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path

import ujson as json
from label_studio_sdk._extensions.label_studio_tools.core.utils.io import get_local_path
from label_studio_sdk.converter.converter import Converter, Format
from label_studio_sdk.converter.keypoints import (
    build_kp_order,
    process_keypoints_for_coco,
    update_categories_for_keypoints,
)
from label_studio_sdk.converter.utils import (
    ensure_dir,
    get_annotator,
    get_polygon_area,
    get_polygon_bounding_box,
)
from PIL import Image

logger = logging.getLogger(__name__)


class FixedConverter(Converter):
    def convert_to_coco(self, input_data, output_dir, output_image_dir=None, is_dir=True):
        def add_image(images, width, height, image_id, image_path):
            images.append(
                {
                    "width": width,
                    "height": height,
                    "id": image_id,
                    "file_name": image_path,
                }
            )
            return images

        self._check_format(Format.COCO)
        ensure_dir(output_dir)
        output_file = os.path.join(output_dir, "result.json")
        if output_image_dir is not None:
            ensure_dir(output_image_dir)
        else:
            output_image_dir = os.path.join(output_dir, "images")
            os.makedirs(output_image_dir, exist_ok=True)
        images, categories, annotations = [], [], []
        categories, category_name_to_id = self._get_labels()
        categories, category_name_to_id = update_categories_for_keypoints(categories, category_name_to_id, self._schema)
        data_key = self._data_keys[0]
        item_iterator = self.iter_from_dir(input_data) if is_dir else self.iter_from_json_file(input_data)
        for item_idx, item in enumerate(item_iterator):
            image_path = item["input"][data_key]
            task_id = item["id"]
            image_id = len(images)
            width = None
            height = None
            # download all images of the dataset, including the ones without annotations
            if not os.path.exists(image_path):
                try:
                    image_path = get_local_path(
                        url=image_path,
                        hostname=self.hostname,
                        project_dir=self.project_dir,
                        image_dir=self.upload_dir,
                        cache_dir=output_image_dir,
                        download_resources=self.download_resources,
                        access_token=self.access_token,
                        task_id=task_id,
                    )
                    # make path relative to output_image_dir
                     ### FIX HERE ### don't use relative path but copy the file to output_image_dir
                    # image_path = os.path.relpath(image_path, output_dir)
                    dest = Path(output_image_dir) / Path(image_path).name
                    shutil.copyfile(image_path, dest)
                    image_path = os.path.relpath(dest, output_dir)
                    #### TO HERE ### needs import shutil and from pathlib import Path
                except:
                    logger.info(
                        "Unable to download {image_path}. The image of {item} will be skipped".format(
                            image_path=image_path, item=item
                        ),
                        exc_info=True,
                    )
            # add image to final images list
            try:
                with Image.open(os.path.join(output_dir, image_path)) as img:
                    width, height = img.size
                images = add_image(images, width, height, image_id, image_path)
            except:
                logger.info(
                    "Unable to open {image_path}, can't extract width and height for COCO export".format(
                        image_path=image_path, item=item
                    ),
                    exc_info=True,
                )

            # skip tasks without annotations
            if not item["output"]:
                # image wasn't load and there are no labels
                if not width:
                    images = add_image(images, width, height, image_id, image_path)

                logger.warning("No annotations found for item #" + str(item_idx))
                continue

            # concatenate results over all tag names
            labels = []
            for key in item["output"]:
                labels += item["output"][key]

            if len(labels) == 0:
                logger.debug(f'Empty bboxes for {item["output"]}')
                continue

            keypoint_labels = []
            for label in labels:
                category_name = None
                for key in ["rectanglelabels", "polygonlabels", "keypointlabels", "labels"]:
                    if key in label and len(label[key]) > 0:
                        category_name = label[key][0]
                        break

                if category_name is None:
                    logger.warning("Unknown label type or labels are empty")
                    continue

                if not height or not width:
                    if "original_width" not in label or "original_height" not in label:
                        logger.debug(f"original_width or original_height not found in {image_path}")
                        continue

                    width, height = label["original_width"], label["original_height"]
                    images = add_image(images, width, height, image_id, image_path)

                if category_name not in category_name_to_id:
                    category_id = len(categories)
                    category_name_to_id[category_name] = category_id
                    categories.append({"id": category_id, "name": category_name})
                category_id = category_name_to_id[category_name]

                annotation_id = len(annotations)

                if "rectanglelabels" in label or "labels" in label:
                    xywh = self.rotated_rectangle(label)
                    if xywh is None:
                        continue

                    x, y, w, h = xywh
                    x = x * label["original_width"] / 100
                    y = y * label["original_height"] / 100
                    w = w * label["original_width"] / 100
                    h = h * label["original_height"] / 100

                    annotations.append(
                        {
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "segmentation": [],
                            "bbox": [x, y, w, h],
                            "ignore": 0,
                            "iscrowd": 0,
                            "area": w * h,
                        }
                    )
                elif "polygonlabels" in label:
                    points_abs = [(x / 100 * width, y / 100 * height) for x, y in label["points"]]
                    x, y = zip(*points_abs)

                    annotations.append(
                        {
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "segmentation": [[coord for point in points_abs for coord in point]],
                            "bbox": get_polygon_bounding_box(x, y),
                            "ignore": 0,
                            "iscrowd": 0,
                            "area": get_polygon_area(x, y),
                        }
                    )
                elif "keypointlabels" in label:
                    keypoint_labels.append(label)
                else:
                    raise ValueError("Unknown label type")

                if os.getenv("LABEL_STUDIO_FORCE_ANNOTATOR_EXPORT"):
                    annotations[-1].update({"annotator": get_annotator(item)})
            if keypoint_labels:
                kp_order = build_kp_order(self._schema)
                annotations.append(
                    process_keypoints_for_coco(
                        keypoint_labels,
                        kp_order,
                        annotation_id=len(annotations),
                        image_id=image_id,
                        category_name_to_id=category_name_to_id,
                    )
                )

        with io.open(output_file, mode="w", encoding="utf8") as fout:
            json.dump(
                {
                    "images": images,
                    "categories": categories,
                    "annotations": annotations,
                    "info": {
                        "year": datetime.now().year,
                        "version": "1.0",
                        "description": "",
                        "contributor": "Label Studio",
                        "url": "",
                        "date_created": str(datetime.now()),
                    },
                },
                fout,
                indent=2,
            )
