
//! ort inference: YOLO26 detector pre/post-processing + session wrapper.
//! Pre/post exactness is the parity game: letterbox pad 114, RGB, /255,
//! per-class conf floors, class filter [0,2,3,5,7], max_det 300,
//! YOLO26 NMS-free head decode (detector.py semantics).
use ibvap_core::{conf_floor, label_for, Config, Detection, Letterbox};
use ndarray::Array4;

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("ort: {0}")] Ort(String),
    #[error("bad output shape: {0:?}")] Shape(Vec<usize>),
}

/// RGB image -> NCHW f32 tensor, letterboxed to `size`, pad value 114.
pub fn preprocess(img: &image::RgbImage, size: u32) -> (Array4<f32>, Letterbox) {
    let (w, h) = img.dimensions();
    let lb = Letterbox::new(w, h, size);
    let nw = (w as f32 * lb.scale).round() as u32;
    let nh = (h as f32 * lb.scale).round() as u32;
    let resized = image::imageops::resize(img, nw, nh, image::imageops::FilterType::Triangle);
    let mut t = Array4::<f32>::from_elem((1, 3, size as usize, size as usize), 114.0 / 255.0);
    let (ox, oy) = (lb.pad_x.round() as u32, lb.pad_y.round() as u32);
    for y in 0..nh { for x in 0..nw {
        let p = resized.get_pixel(x, y);
        for c in 0..3 {
            t[[0, c, (y + oy) as usize, (x + ox) as usize]] = p[c] as f32 / 255.0;
        }
    }}
    (t, lb)
}

/// Decode YOLO26 output. Handles NMS-free head [1, N, 6]
/// (x1,y1,x2,y2,conf,class) and classic [1, 4+nc, anchors] (cx,cy,w,h,...).
pub fn decode(data: &[f32], shape: &[usize], lb: &Letterbox, src_w: u32, src_h: u32,
              cfg: Option<&Config>) -> Result<Vec<Detection>, InferError> {
    let mut out = vec![];
    let keep = |class_id: i64, conf: f32| -> bool {
        matches!(class_id, 0|2|3|5|7) && conf >= conf_floor(class_id, cfg)
    };
    match shape {
        [1, n, 6] => {
            for i in 0..*n {
                let r = &data[i*6..i*6+6];
                let (conf, class_id) = (r[4], r[5].round() as i64);
                if conf <= 0.0 || !keep(class_id, conf) { continue; }
                out.push(Detection { class_id, label: label_for(class_id), conf,
                    bbox: lb.unmap([r[0], r[1], r[2], r[3]], src_w, src_h), track_id: None });
            }
        }
        [1, c, anchors] if *c > 6 => {
            let nc = c - 4;
            for a in 0..*anchors {
                let (mut best_conf, mut best_cls) = (0f32, 0i64);
                for k in 0..nc {
                    let v = data[(4 + k) * anchors + a];
                    if v > best_conf { best_conf = v; best_cls = k as i64; }
                }
                if !keep(best_cls, best_conf) { continue; }
                let (cx, cy) = (data[a], data[anchors + a]);
                let (bw, bh) = (data[2*anchors + a], data[3*anchors + a]);
                out.push(Detection { class_id: best_cls, label: label_for(best_cls), conf: best_conf,
                    bbox: lb.unmap([cx-bw/2., cy-bh/2., cx+bw/2., cy+bh/2.], src_w, src_h),
                    track_id: None });
            }
            // classic head needs NMS
            out.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
            let mut kept: Vec<Detection> = vec![];
            for d in out {
                if kept.iter().all(|k| ibvap_core::iou(k.bbox, d.bbox) < 0.5) { kept.push(d); }
            }
            out = kept;
        }
        other => return Err(InferError::Shape(other.to_vec())),
    }
    out.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
    out.truncate(300);
    Ok(out)
}

pub struct Detector { _env: ort::environment::Environment, session: ort::session::Session, pub size: u32, pub batch: usize }
impl Detector {
    pub fn load(path: &std::path::Path) -> Result<Self, InferError> {
        Self::load_batch(path, 8)
    }
    /// Exported model has fixed input (max_batch,3,640,640); short
    /// batches are padded (detector.py / config model.max_batch=8).
    pub fn load_batch(path: &std::path::Path, batch: usize) -> Result<Self, InferError> {
        let env = ort::init().build().map_err(|e| InferError::Ort(e.to_string()))?;
        let session = ort::session::Session::builder(&env)
            .map_err(|e| InferError::Ort(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| InferError::Ort(e.to_string()))?;
        Ok(Self { _env: env, session, size: 640, batch })
    }
    pub fn detect(&mut self, img: &image::RgbImage, cfg: Option<&Config>)
        -> Result<Vec<Detection>, InferError> {
        Ok(self.detect_batch(&[img], cfg)?.into_iter().next().unwrap_or_default())
    }
    pub fn detect_batch(&mut self, imgs: &[&image::RgbImage], cfg: Option<&Config>)
        -> Result<Vec<Vec<Detection>>, InferError> {
        let size = self.size as usize;
        let mut tensor = Array4::<f32>::from_elem((self.batch, 3, size, size), 114.0 / 255.0);
        let mut lbs = vec![];
        for (i, img) in imgs.iter().take(self.batch).enumerate() {
            let (t, lb) = preprocess(img, self.size);
            lbs.push(lb);
            for c in 0..3 { for y in 0..size { for x in 0..size {
                tensor[[i, c, y, x]] = t[[0, c, y, x]];
            }}}
        }
        let input = ort::value::Tensor::from_array(tensor)
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let outputs = self.session.run(ort::inputs![input])
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| InferError::Ort(e.to_string()))?;
        let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let mut out = vec![];
        match shape.as_slice() {
            [b, n, 6] => {
                for i in 0..imgs.len().min(*b) {
                    let slice = &data[i * n * 6..(i + 1) * n * 6];
                    let (w, h) = imgs[i].dimensions();
                    out.push(decode(slice, &[1, *n, 6], &lbs[i], w, h, cfg)?);
                }
            }
            [1, _, _] => {
                let (w, h) = imgs[0].dimensions();
                out.push(decode(data, &shape, &lbs[0], w, h, cfg)?);
            }
            other => return Err(InferError::Shape(other.to_vec())),
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_nms_free_head() {
        let lb = Letterbox::new(1280, 720, 640);
        // one person conf .9 at model box, one low-conf car filtered, one dog filtered
        let data = vec![
            320., 320., 400., 500., 0.9, 0.,
            0., 0., 50., 50., 0.2, 2.,
            0., 0., 50., 50., 0.99, 16.,
        ];
        let dets = decode(&data, &[1, 3, 6], &lb, 1280, 720, None).unwrap();
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].label, "person");
        assert!((dets[0].bbox[0] - 640.).abs() < 1.0);
    }
    #[test]
    fn decode_classic_head_with_nms() {
        let lb = Letterbox::new(640, 640, 640);
        // [1, 84, 2]: two overlapping person anchors
        let mut data = vec![0f32; 84 * 2];
        for a in 0..2 {
            data[a] = 320.; data[2 + a] = 320.; data[4 + a] = 100.; data[6 + a] = 200.;
            data[8 + a] = if a == 0 { 0.9 } else { 0.8 }; // class 0 score row 4
        }
        let dets = decode(&data, &[1, 84, 2], &lb, 640, 640, None).unwrap();
        assert_eq!(dets.len(), 1);
        assert!((dets[0].conf - 0.9).abs() < 1e-6);
    }
    #[test]
    fn preprocess_shape_and_pad() {
        let img = image::RgbImage::from_pixel(1280, 720, image::Rgb([255, 0, 0]));
        let (t, lb) = preprocess(&img, 640);
        assert_eq!(t.shape(), &[1, 3, 640, 640]);
        assert!((t[[0,0,0,0]] - 114.0/255.0).abs() < 1e-6); // pad row
        assert!((t[[0,0,320,320]] - 1.0).abs() < 0.05);     // red centre
        assert!((lb.scale - 0.5).abs() < 1e-6);
    }
    #[test]
    fn bad_shape_named() {
        let lb = Letterbox::new(640, 640, 640);
        assert!(decode(&[0.], &[7], &lb, 640, 640, None).is_err());
    }
}
