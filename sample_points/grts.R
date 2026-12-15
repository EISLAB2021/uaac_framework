suppressPackageStartupMessages({
  library(sf)
  library(spsurvey)
})

args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 3) {
  cat("Usage: Rscript grts_sampling.R <input_shp> <output_shp> <n_points> [epsg] [seed]\n")
  cat("Example:     Rscript grts_sampling.R study_area.shp grts_pts.shp 100 6676 42\n")
  quit(status = 1)
}

input_shp  <- args[1]
out_param <- args[2]
n_points   <- as.integer(args[3])
seed_val   <- as.integer(args[4])
epsg_code  <- if (length(args) >= 5) as.integer(args[5]) else 6676

base_name  <- tools::file_path_sans_ext(basename(out_param))
parent_dir <- dirname(out_param)

target_dir <- file.path(parent_dir, base_name)
dir.create(target_dir, recursive = TRUE, showWarnings = FALSE)

final_shp_path <- file.path(target_dir, paste0(base_name, ".shp"))

set.seed(seed_val)

cat(sprintf("Reading: %s\n", input_shp))
poly_sf <- st_read(input_shp, quiet = TRUE)

if (!is.na(epsg_code)) {
  poly_sf <- st_transform(poly_sf, crs = epsg_code)
  cat(sprintf("Transformed to EPSG:%d \n", epsg_code))
}

cat(sprintf("Sampling...\n", n_points))
design_res <- grts(poly_sf, n_base = n_points)

pts_sf <- design_res$sites_base

pts_sf$CID  <- 1
pts_sf$PtID <- 1:nrow(pts_sf)

pts_sf <- pts_sf[, c("CID", "PtID", "geometry")]

st_write(pts_sf, final_shp_path, quiet = TRUE, append = FALSE, layer_options = "ENCODING=UTF-8")

cat(sprintf("Saved: %s (%d points / EPSG:%d)\n", final_shp_path, nrow(pts_sf), epsg_code))
