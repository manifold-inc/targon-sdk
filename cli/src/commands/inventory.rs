use std::collections::BTreeMap;
use std::io::IsTerminal;

use clap::{Args, Subcommand};
use colored::{Color, Colorize};

use crate::client::types::{Inventory, InventoryFilter, InventoryReservation, InventorySpec};
use crate::commands::Context;
use crate::error::{CliError, Result};
use crate::output::{format, palettes, prompt, style};

/// Types fetched for the default mixed inventory view.
const ALL_TYPES: &[&str] = &["vm", "bm"];

/// Minimum SKU column width; it grows to fit the longest name listed.
const COL_SKU: usize = 17;
const COL_TYPE: usize = 8;
const COL_REGION: usize = 8;
const COL_GPU: usize = 4;
/// Minimum CPU vendor column width; it grows to fit the longest vendor.
const COL_CPU: usize = 6;
const COL_CORES: usize = 6;
const COL_MEMORY: usize = 8;
const COL_PRICE: usize = 10;
const COL_AVAIL: usize = 5;

/// Labels sit on their own line under the SKU they belong to.
const LABEL_MARK: &str = "↳";

/// Heading of the section listing the organization's own capacity.
const RESERVED_TITLE: &str = "RESERVED FOR YOU";
/// Shown for a reservation no workload is placed on yet.
const UNASSIGNED: &str = "unassigned";
/// Width of the `❯ ` marker in front of every row of the deploy picker.
const PICKER_INDENT: usize = 2;
const ELLIPSIS: &str = "…";
const RESERVATIONS_PLAIN_HEADER: &str = "RESERVATION\tSKU\tTYPE\tREGION\tSTATUS\tWORKLOAD\tENDS";

/// Columns added after 4.3.0 trail FAMILY so the positions scripts already
/// parse do not move; CORES keeps the slot VCPU had.
const PLAIN_HEADER: &str =
    "SKU\tTYPE\tREGION\tGPU\tCORES\tMEMORY\tPRICE\tAVAIL\tFAMILY\tRESERVED\tRESERVED_FREE\tLABELS\tCPU\tGPU_VENDOR";

#[derive(Debug, Args)]
pub struct InventoryArgs {
    /// Filter by offering type: vm, bm
    #[arg(long = "type", value_name = "TYPE", global = true)]
    pub resource_type: Option<String>,
    /// Only show GPU resources
    #[arg(long, global = true)]
    pub gpu: bool,
    /// Filter by region (see `targon region`)
    #[arg(long, value_name = "UID", global = true)]
    pub region: Option<String>,
    /// Hide sold-out SKUs (a free reservation counts as stock)
    #[arg(long, global = true)]
    pub available: bool,
    /// Only show SKUs the organization holds reservations on
    #[arg(long)]
    pub reserved: bool,
    #[command(subcommand)]
    pub command: Option<InventoryCommands>,
}

#[derive(Debug, Subcommand)]
pub enum InventoryCommands {
    /// Show one SKU
    Get { sku: String },
}

pub async fn handle(ctx: &Context, args: &InventoryArgs) -> Result<()> {
    match &args.command {
        None => {
            list(
                ctx,
                args.resource_type.clone(),
                args.gpu,
                args.region.clone(),
                args.available,
                args.reserved,
            )
            .await
        }
        Some(InventoryCommands::Get { sku }) => get(ctx, sku, args.region.clone()).await,
    }
}

async fn list(
    ctx: &Context,
    resource_type: Option<String>,
    gpu: bool,
    region: Option<String>,
    available_only: bool,
    reserved_only: bool,
) -> Result<()> {
    if reserved_only {
        // Reservations only come back on the org-scoped route.
        ctx.org()?;
    }

    let mut items = fetch_inventory(ctx, resource_type.as_deref(), gpu, region.as_deref()).await?;
    apply_filters(&mut items, available_only, reserved_only);

    if ctx.json() {
        return format::print_json(&items);
    }
    let terminal = std::io::stdout().is_terminal();

    if reserved_only {
        // `--reserved` answers "what do I hold", so it lists reservations
        // rather than SKUs.
        let rows = reservation_rows(&items, available_only);
        if rows.is_empty() {
            style::dim("no reserved inventory");
        } else if terminal {
            print_reservations(&rows);
        } else {
            print_reservations_plain(&rows);
        }
        return Ok(());
    }

    if items.is_empty() {
        style::dim("no inventory available");
        return Ok(());
    }

    if terminal {
        print_grouped(&items, available_only);
    } else {
        print_plain(&items);
    }
    Ok(())
}

fn apply_filters(items: &mut Vec<Inventory>, available_only: bool, reserved_only: bool) {
    if available_only {
        items.retain(|i| !i.sold_out());
    }
    if reserved_only {
        items.retain(|i| i.reserved_total() > 0);
    }
}

async fn fetch_inventory(
    ctx: &Context,
    resource_type: Option<&str>,
    gpu: bool,
    region: Option<&str>,
) -> Result<Vec<Inventory>> {
    let gpu = gpu.then_some(true);
    if let Some(resource_type) = resource_type {
        return fetch_one(ctx, resource_type, gpu, region).await;
    }

    // Default mixed view: fan-out per offering type and merge.
    let mut items = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for ty in ALL_TYPES {
        let batch = fetch_one(ctx, ty, gpu, region).await?;
        for item in batch {
            let key = (
                item.name.clone(),
                item.resource_type.to_ascii_lowercase(),
                item.region_uid().unwrap_or_default().to_string(),
            );
            if seen.insert(key) {
                items.push(item);
            }
        }
    }
    Ok(items)
}

/// The org-scoped route carries the organization's reservations, so it is
/// preferred whenever an org is selected; the public route is the fallback.
pub(crate) async fn fetch_one(
    ctx: &Context,
    resource_type: &str,
    gpu: Option<bool>,
    region: Option<&str>,
) -> Result<Vec<Inventory>> {
    let filter = InventoryFilter {
        resource_type: Some(resource_type.to_string()),
        gpu,
        region: region.map(str::to_string),
    };
    match ctx.org.as_deref() {
        Some(org) => ctx
            .client
            .inventory()
            .list_for_org(org, &filter)
            .await
            .map_err(Into::into),
        None => ctx
            .client
            .inventory()
            .list(&filter)
            .await
            .map_err(Into::into),
    }
}

fn print_grouped(items: &[Inventory], available_only: bool) {
    // A reserved SKU is listed twice: under the organization's own capacity
    // and, like every other SKU, under on-demand stock. `--available` hides
    // whichever of the two has nothing left to deploy on.
    let held: Vec<&Inventory> = items
        .iter()
        .filter(|i| i.reserved_total() > 0 && (!available_only || i.reserved_free() > 0))
        .collect();
    let on_demand = items.iter().filter(|i| !available_only || i.available > 0);
    let groups = group_by_family(on_demand);
    let reserved: usize = items.iter().map(Inventory::reserved_total).sum();
    let layout = Layout::of(items);
    let width = layout.width();

    let header = [
        pad_header("SKU", layout.sku),
        pad_header("TYPE", COL_TYPE),
        pad_header("REGION", COL_REGION),
        pad_header("GPU", COL_GPU),
        pad_header("CPU", layout.cpu),
        pad_header("CORES", COL_CORES),
        pad_header("MEMORY", COL_MEMORY),
        pad_header("PRICE", COL_PRICE),
        pad_header("AVAIL", COL_AVAIL),
    ];
    println!();
    println!("  {}", header.join(" "));
    println!();

    if !held.is_empty() {
        print_family_header(RESERVED_TITLE, width);
        for item in &held {
            print_row(item, &layout, Section::Reserved);
        }
        println!();
    }

    for (family, rows) in &groups {
        print_family_header(family, width);
        for item in rows {
            print_row(item, &layout, Section::OnDemand);
        }
        println!();
    }

    let total = items.len();
    let in_stock = items.iter().filter(|i| !i.sold_out()).count();
    let sku_word = if total == 1 { "SKU" } else { "SKUs" };
    let avail = if palettes::colors_enabled() {
        in_stock.to_string().color(palettes::SUCCESS).to_string()
    } else {
        in_stock.to_string()
    };
    let mut summary = vec![
        format!(
            "{} {}",
            total.to_string().color(palettes::DIM),
            sku_word.color(palettes::DIM)
        ),
        format!("{avail} {}", "available now".color(palettes::DIM)),
    ];
    let hints = if reserved > 0 {
        summary.push(format!(
            "{} {}",
            reserved.to_string().color(palettes::ACCENT),
            "reserved".color(palettes::DIM)
        ));
        "--type vm|bm · --region · --available · --reserved"
    } else {
        "--type vm|bm · --region · --available hides sold-out"
    };
    summary.push(hints.color(palettes::DIM).to_string());
    let sep = format!(" {} ", style::SEP.color(palettes::DIM));
    println!("  {}", summary.join(&sep));
}

fn print_plain(items: &[Inventory]) {
    println!("{PLAIN_HEADER}");
    for item in items {
        println!("{}", plain_row(item));
    }
}

fn plain_row(item: &Inventory) -> String {
    let ty = format::inventory_type_label(&item.resource_type);
    let specs = RowSpecs::of(item);
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        item.name,
        ty,
        region_label(item),
        specs.gpu,
        specs.cores,
        specs.memory,
        format::cost_per_hour(item.cost_per_hour),
        item.available.max(0),
        hardware_family(item),
        item.reserved_total(),
        item.reserved_free(),
        item.labels.join(","),
        specs.cpu,
        gpu_vendor(&item.spec).unwrap_or_default(),
    )
}

/// `Spot Instance, …`; empty for the many SKUs that carry no label.
fn labels_cell(item: &Inventory) -> String {
    item.labels.join(", ")
}

/// A spec field the API left out or sent empty is treated the same way.
fn text(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|v| !v.is_empty())
}

fn gpu_vendor(spec: &InventorySpec) -> Option<String> {
    text(&spec.gpu_vendor).map(format::vendor)
}

/// `NVIDIA H100`. The `gpu_type` alias already carries the vendor, so it is
/// used as is when the API sends no model.
pub(crate) fn gpu_label(spec: &InventorySpec) -> Option<String> {
    match (gpu_vendor(spec), text(&spec.gpu_model)) {
        (Some(vendor), Some(model)) => Some(format!("{vendor} {model}")),
        (None, Some(model)) => Some(model.to_string()),
        (_, None) => text(&spec.gpu_type).map(str::to_string),
    }
}

/// `Intel XENON`: vendor and, where the API names one, the model.
fn cpu_label(spec: &InventorySpec) -> Option<String> {
    let vendor = text(&spec.cpu_vendor).map(format::vendor);
    match (vendor, text(&spec.cpu_model)) {
        (Some(vendor), Some(model)) => Some(format!("{vendor} {model}")),
        (Some(vendor), None) => Some(vendor),
        (None, model) => model.map(str::to_string),
    }
}

/// `6 (2 free)`: reservations held on the SKU, and how many of them can
/// still take a workload.
fn reserved_cell(item: &Inventory) -> String {
    match item.reserved_total() {
        0 => "–".to_string(),
        total => format!("{total} ({} free)", item.reserved_free()),
    }
}

fn region_label(item: &Inventory) -> String {
    item.region_uid().unwrap_or("–").to_string()
}

fn print_family_header(family: &str, width: usize) {
    let fill = width.saturating_sub(family.chars().count() + 1);
    if palettes::colors_enabled() {
        println!(
            "  {} {}",
            family.color(palettes::HEADER).bold(),
            "─".repeat(fill).color(palettes::BORDER)
        );
    } else {
        println!("  {family} {}", "─".repeat(fill));
    }
}

/// Which capacity a row describes, and so what its last cell counts.
#[derive(Clone, Copy)]
enum Section {
    /// The organization's reservations: `2 of 6 free · ends …`.
    Reserved,
    /// Shared stock anyone can deploy on: the AVAIL count.
    OnDemand,
}

fn print_row(item: &Inventory, layout: &Layout, section: Section) {
    let ty = format::inventory_type_label(&item.resource_type);
    let region = region_label(item);
    let specs = RowSpecs::of(item);
    let price = format::cost_per_hour(item.cost_per_hour);
    let labels = labels_cell(item);
    // The row is dimmed when this section has nothing left to deploy on.
    let (capacity, usable, color) = match section {
        Section::Reserved => (
            reserved_summary(item),
            item.reserved_free() > 0,
            palettes::ACCENT,
        ),
        Section::OnDemand if item.available > 0 => {
            (item.available.to_string(), true, palettes::SUCCESS)
        }
        Section::OnDemand => ("–".to_string(), false, palettes::SUCCESS),
    };

    let cells = if usable {
        vec![
            format!("{:<width$}", item.name, width = layout.sku),
            color_pad(&ty, COL_TYPE, palettes::workload_type_color(&ty)),
            format!("{region:<COL_REGION$}"),
            format!("{:<COL_GPU$}", specs.gpu),
            format!("{:<width$}", specs.cpu, width = layout.cpu),
            format!("{:<COL_CORES$}", specs.cores),
            format!("{:<COL_MEMORY$}", specs.memory),
            format!("{price:<COL_PRICE$}"),
            color_pad(&capacity, COL_AVAIL, color),
        ]
    } else {
        vec![
            dim_pad(&item.name, layout.sku),
            dim_pad(&ty, COL_TYPE),
            dim_pad(&region, COL_REGION),
            dim_pad(&specs.gpu, COL_GPU),
            dim_pad(&specs.cpu, layout.cpu),
            dim_pad(&specs.cores, COL_CORES),
            dim_pad(&specs.memory, COL_MEMORY),
            dim_pad(&price, COL_PRICE),
            dim_pad(&capacity, COL_AVAIL),
        ]
    };
    println!("  {}", cells.join(" "));
    print_labels(&labels);
}

/// `2 of 6 free · ends 2027-07-01`. When the reservations end on different
/// days, the earliest one is shown.
fn reserved_summary(item: &Inventory) -> String {
    let mut summary = format!("{} of {} free", item.reserved_free(), item.reserved_total());
    let earliest = item
        .reserved
        .iter()
        .flat_map(|r| &r.reservations)
        .filter_map(|r| r.reservation_end_at)
        .min();
    if let Some(end) = earliest {
        summary.push_str(&format!(" {} ends {}", style::SEP, end.format("%Y-%m-%d")));
    }
    summary
}

/// One row per reservation for `--reserved`, SKUs in name order.
fn reservation_rows(
    items: &[Inventory],
    free_only: bool,
) -> Vec<(&Inventory, &InventoryReservation)> {
    let mut skus: Vec<&Inventory> = items.iter().collect();
    skus.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then_with(|| a.region_uid().cmp(&b.region_uid()))
    });
    skus.into_iter()
        .flat_map(|item| {
            item.reserved
                .iter()
                .flat_map(|r| &r.reservations)
                .map(move |r| (item, r))
        })
        .filter(|(_, r)| !free_only || r.is_free())
        .collect()
}

fn ends_label(reservation: &InventoryReservation) -> String {
    match reservation.reservation_end_at {
        Some(end) => end.format("%Y-%m-%d").to_string(),
        None => "–".to_string(),
    }
}

fn print_reservations(rows: &[(&Inventory, &InventoryReservation)]) {
    let longest = |header: &str, cell: fn(&(&Inventory, &InventoryReservation)) -> usize| {
        rows.iter().map(cell).max().unwrap_or(0).max(header.len()) + 1
    };
    let uid_col = longest("RESERVATION", |(_, r)| r.uid.chars().count());
    let sku_col = longest("SKU", |(item, _)| item.name.chars().count());
    let status_col = longest("STATUS", |(_, r)| {
        style::visible_width(&format::state_badge(&r.status))
    });
    let workload_col = longest("WORKLOAD", |(_, r)| {
        r.workload_uid.as_deref().map_or(UNASSIGNED.len(), str::len)
    });

    println!();
    println!(
        "  {}",
        [
            pad_header("RESERVATION", uid_col),
            pad_header("SKU", sku_col),
            pad_header("TYPE", COL_TYPE),
            pad_header("REGION", COL_REGION),
            pad_header("STATUS", status_col),
            pad_header("WORKLOAD", workload_col),
            pad_header("ENDS", 0),
        ]
        .join(" ")
    );
    println!();

    for (item, reservation) in rows {
        let ty = format::inventory_type_label(&item.resource_type);
        // The badge carries its own colour, so it is padded by what shows.
        let status = format::state_badge(&reservation.status);
        let status_pad = status_col.saturating_sub(style::visible_width(&status));
        let workload = match reservation.workload_uid.as_deref() {
            Some(uid) => format!("{uid:<workload_col$}"),
            None => dim_pad(UNASSIGNED, workload_col),
        };
        println!(
            "  {}",
            [
                color_pad(&reservation.uid, uid_col, palettes::ACCENT),
                format!("{:<sku_col$}", item.name),
                color_pad(&ty, COL_TYPE, palettes::workload_type_color(&ty)),
                format!("{:<COL_REGION$}", region_label(item)),
                format!("{status}{}", " ".repeat(status_pad)),
                workload,
                ends_label(reservation),
            ]
            .join(" ")
        );
    }

    let total = rows.len();
    let free = rows.iter().filter(|(_, r)| r.is_free()).count();
    let word = if total == 1 {
        "reservation"
    } else {
        "reservations"
    };
    let sep = format!(" {} ", style::SEP.color(palettes::DIM));
    println!();
    println!(
        "  {}",
        [
            format!("{total} {word}").color(palettes::DIM).to_string(),
            format!(
                "{} {}",
                free.to_string().color(palettes::ACCENT),
                "free".color(palettes::DIM)
            ),
            "deploy with --reservation <uid>"
                .color(palettes::DIM)
                .to_string(),
        ]
        .join(&sep)
    );
}

fn print_reservations_plain(rows: &[(&Inventory, &InventoryReservation)]) {
    println!("{RESERVATIONS_PLAIN_HEADER}");
    for (item, reservation) in rows {
        println!("{}", reservation_plain_row(item, reservation));
    }
}

fn reservation_plain_row(item: &Inventory, reservation: &InventoryReservation) -> String {
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}",
        reservation.uid,
        item.name,
        format::inventory_type_label(&item.resource_type),
        region_label(item),
        reservation.status,
        reservation.workload_uid.as_deref().unwrap_or("–"),
        ends_label(reservation),
    )
}

fn print_labels(labels: &str) {
    if !labels.is_empty() {
        println!("    {}", labels_line(labels).color(palettes::DIM));
    }
}

fn labels_line(labels: &str) -> String {
    format!("{LABEL_MARK} {labels}")
}

/// The spec cells a row shows, in both the table and the piped output.
struct RowSpecs {
    /// GPU count, e.g. `8×`; the model and vendor are in the group header.
    gpu: String,
    /// CPU vendor, e.g. `Intel`.
    cpu: String,
    cores: String,
    memory: String,
}

impl RowSpecs {
    fn of(item: &Inventory) -> Self {
        let vendor = text(&item.spec.cpu_vendor).map(format::vendor);
        Self {
            gpu: format::gpu_count(item.spec.gpu_count),
            cpu: vendor.unwrap_or_else(|| "–".to_string()),
            cores: format::cores(item.spec.cpu()),
            memory: format::mib_to_human(item.spec.mem()),
        }
    }
}

/// Groups are ranked by GPU family and titled with the vendor in front.
fn group_by_family<'a>(
    items: impl IntoIterator<Item = &'a Inventory>,
) -> Vec<(String, Vec<&'a Inventory>)> {
    let mut map: BTreeMap<(u8, String), Vec<&Inventory>> = BTreeMap::new();
    for item in items {
        let (rank, _) = family_sort_key(&hardware_family(item));
        map.entry((rank, family_title(item)))
            .or_default()
            .push(item);
    }
    map.into_iter()
        .map(|((_, family), mut rows)| {
            rows.sort_by(|a, b| {
                a.name
                    .cmp(&b.name)
                    .then_with(|| a.resource_type.cmp(&b.resource_type))
            });
            (family, rows)
        })
        .collect()
}

fn hardware_family(item: &Inventory) -> String {
    if let Some(gpu) = item.spec.gpu() {
        return normalize_gpu_family(gpu);
    }

    let name = item.name.to_ascii_lowercase();
    if let Some(family) = family_from_name(&name) {
        return family;
    }
    if !item.gpu || item.spec.gpu_count == 0 {
        return "CPU".to_string();
    }
    "OTHER".to_string()
}

fn normalize_gpu_family(gpu: &str) -> String {
    let g = gpu.to_ascii_uppercase().replace('_', " ");
    if g.contains("B200") {
        return "B200".to_string();
    }
    if g.contains("H200") {
        return "H200".to_string();
    }
    if g.contains("H100") {
        return "H100".to_string();
    }
    if g.contains("A100") {
        return "A100".to_string();
    }
    if g.contains("4090") {
        return "RTX 4090".to_string();
    }
    if g.contains("3090") {
        return "RTX 3090".to_string();
    }
    if g.contains("A6000") {
        return "A6000".to_string();
    }
    // Fall back to a cleaned display of the GPU string.
    gpu.split_whitespace().last().unwrap_or(gpu).to_string()
}

fn family_from_name(name: &str) -> Option<String> {
    if name.contains("b200") {
        Some("B200".into())
    } else if name.contains("h200") {
        Some("H200".into())
    } else if name.contains("h100") {
        Some("H100".into())
    } else if name.contains("a100") {
        Some("A100".into())
    } else if name.contains("4090") || name.contains("rtx4090") {
        Some("RTX 4090".into())
    } else if name.starts_with("cpu") || name.contains("cpu-") {
        Some("CPU".into())
    } else {
        None
    }
}

fn family_sort_key(family: &str) -> (u8, String) {
    let rank = match family {
        "CPU" => 0,
        "RTX 3090" => 10,
        "RTX 4090" => 11,
        "A6000" => 20,
        "A100" => 30,
        "H100" => 40,
        "H200" => 41,
        "B200" => 42,
        "OTHER" => 180,
        _ => 100,
    };
    (rank, family.to_string())
}

/// Group title: the GPU family with its vendor in front, e.g. `NVIDIA H100`.
/// The vendor is only added next to a real model; the `gpu_type` alias
/// already names it.
fn family_title(item: &Inventory) -> String {
    let family = hardware_family(item);
    match gpu_vendor(&item.spec) {
        Some(vendor) if text(&item.spec.gpu_model).is_some() => format!("{vendor} {family}"),
        _ => family,
    }
}

/// Column layout shared by every row of one listing.
struct Layout {
    /// Width of the SKU column.
    sku: usize,
    /// Width of the CPU vendor column.
    cpu: usize,
}

impl Layout {
    fn of(items: &[Inventory]) -> Self {
        let longest = |cell: fn(&Inventory) -> usize| items.iter().map(cell).max().unwrap_or(0);
        Self {
            sku: longest(|i| i.name.chars().count()).max(COL_SKU),
            cpu: longest(|i| RowSpecs::of(i).cpu.chars().count()).max(COL_CPU),
        }
    }

    fn width(&self) -> usize {
        self.sku
            + 1
            + COL_TYPE
            + 1
            + COL_REGION
            + 1
            + COL_GPU
            + 1
            + self.cpu
            + 1
            + COL_CORES
            + 1
            + COL_MEMORY
            + 1
            + COL_PRICE
            + 1
            + COL_AVAIL
    }
}

fn pad_header(label: &str, width: usize) -> String {
    color_pad(label, width, palettes::DIM)
}

fn dim_pad(value: &str, width: usize) -> String {
    color_pad(value, width, palettes::DIM)
}

fn color_pad(value: &str, width: usize, color: Color) -> String {
    let s = format!("{value:<width$}");
    if palettes::colors_enabled() {
        s.color(color).to_string()
    } else {
        s
    }
}

async fn get(ctx: &Context, sku: &str, region: Option<String>) -> Result<()> {
    let items = fetch_inventory(ctx, None, false, region.as_deref()).await?;
    let matches: Vec<&Inventory> = items.iter().filter(|i| i.name == sku).collect();
    if matches.is_empty() {
        return Err(CliError::Config(format!("unknown sku '{sku}'")));
    }

    if ctx.json() {
        if matches.len() == 1 {
            return format::print_json(matches[0]);
        }
        return format::print_json(&matches);
    }

    for (idx, item) in matches.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let ty = format::inventory_type_label(&item.resource_type);
        style::field("SKU", &item.name);
        style::field("Display", &item.display_name);
        if !item.description.is_empty() {
            style::field("Description", &item.description);
        }
        style::field(
            "Type",
            ty.color(palettes::workload_type_color(&ty)).to_string(),
        );
        style::field("Family", family_title(item));
        if !item.labels.is_empty() {
            style::field("Labels", labels_cell(item));
        }
        if let Some(region) = &item.region {
            style::field(
                "Region",
                format!("{} ({})", region.display_name, region.uid),
            );
        }
        style::field(
            "GPU",
            format::gpu_spec(gpu_label(&item.spec).as_deref(), item.spec.gpu_count),
        );
        style::field(
            "CPU",
            cpu_label(&item.spec).unwrap_or_else(|| "–".to_string()),
        );
        style::field("Cores", format::cores(item.spec.cpu()));
        style::field("Memory", format::mib_to_human(item.spec.mem()));
        style::field("Storage", format::mib_to_human(item.spec.disk()));
        style::field("Price", format::cost_per_hour(item.cost_per_hour));
        let avail = if item.available > 0 {
            item.available
                .to_string()
                .color(palettes::SUCCESS)
                .to_string()
        } else {
            "–".color(palettes::DIM).to_string()
        };
        style::field("Available", avail);
        if let Some(reserved) = &item.reserved {
            style::field("Reserved", reserved_cell(item));
            for reservation in &reserved.reservations {
                style::field("Reservation", reservation_line(reservation));
            }
            if let Some(free) = reserved.reservations.iter().find(|r| r.is_free()) {
                style::hint(deploy_hint(item, &free.uid));
            }
        }
    }
    Ok(())
}

/// `rsv-… · ● active · unassigned · ends 2027-03-01`
fn reservation_line(reservation: &InventoryReservation) -> String {
    let mut parts = vec![
        reservation.uid.color(palettes::ACCENT).to_string(),
        format::state_badge(&reservation.status),
        reservation
            .workload_uid
            .clone()
            .unwrap_or_else(|| "unassigned".to_string()),
    ];
    if let Some(end) = reservation.reservation_end_at {
        parts.push(format!("ends {}", end.format("%Y-%m-%d")));
    }
    parts.join(&format!(" {} ", style::SEP))
}

/// Bare metal is region-scoped, so its deploy command needs the region too.
fn deploy_hint(item: &Inventory, reservation_uid: &str) -> String {
    let bm = format::inventory_type_label(&item.resource_type) == "BM";
    let family = if bm { "bm" } else { "vm" };
    let region = item
        .region_uid()
        .filter(|_| bm)
        .map(|uid| format!(" --region {uid}"))
        .unwrap_or_default();
    format!(
        "deploy on a free reservation: targon {family} deploy --resource {}{region} --reservation {reservation_uid}",
        item.name
    )
}

/// What the deploy picker resolved to.
pub(crate) struct ResourceChoice {
    pub name: String,
    /// Set when the workload goes on one of the organization's reservations
    /// instead of on-demand capacity.
    pub reservation: Option<String>,
}

/// One selectable line of the deploy picker.
struct PickerRow<'a> {
    item: &'a Inventory,
    /// The free reservation a reserved row deploys on; `None` is on-demand.
    reservation: Option<&'a InventoryReservation>,
}

impl PickerRow<'_> {
    fn stock(&self) -> String {
        match self.reservation {
            Some(_) => format!("reserved {} {} free", style::SEP, self.item.reserved_free()),
            None => self.item.available.to_string(),
        }
    }

    /// What replaces the table once a row is picked.
    fn answer(&self) -> String {
        match self.reservation {
            Some(reservation) => format!(
                "{} {} reservation {}",
                self.item.name,
                style::SEP,
                reservation.uid
            ),
            None => self.item.name.clone(),
        }
    }
}

struct PickerTable {
    header: String,
    lines: Vec<String>,
}

/// Interactive resource choice for `vm deploy` / `bm deploy`. `reservation`
/// is the `--reservation` flag: a reservation is held on one SKU, so naming
/// it settles the resource without a prompt.
pub(crate) async fn pick_resource(
    ctx: &Context,
    resource_type: &str,
    region: Option<&str>,
    reservation: Option<&str>,
) -> Result<ResourceChoice> {
    let items = fetch_one(ctx, resource_type, None, region).await?;
    if let Some(uid) = reservation {
        if let Some(item) = items.iter().find(|item| holds(item, uid)) {
            return Ok(ResourceChoice {
                name: item.name.clone(),
                reservation: Some(uid.to_string()),
            });
        }
    }

    let rows = picker_rows(&items, reservation.is_none());
    if rows.is_empty() {
        return Err(CliError::Config(
            "no inventory available to select".to_string(),
        ));
    }
    let table = picker_table(&rows, prompt::width());
    let answers: Vec<String> = rows.iter().map(PickerRow::answer).collect();
    let picked = prompt::select_table("Select a resource", &table.header, &table.lines, &answers)?;
    let row = &rows[picked];
    Ok(ResourceChoice {
        name: row.item.name.clone(),
        reservation: row
            .reservation
            .map(|r| r.uid.clone())
            .or_else(|| reservation.map(str::to_string)),
    })
}

fn holds(item: &Inventory, reservation_uid: &str) -> bool {
    item.reserved
        .as_ref()
        .is_some_and(|r| r.reservations.iter().any(|r| r.uid == reservation_uid))
}

/// Reserved rows first, one per SKU with a free reservation, then whatever
/// has on-demand stock in the order `targon inventory` lists it. A SKU with
/// both appears twice, so the row picked says which capacity is used.
fn picker_rows(items: &[Inventory], offer_reservations: bool) -> Vec<PickerRow<'_>> {
    let mut rows: Vec<PickerRow<'_>> = Vec::new();
    if offer_reservations {
        rows.extend(items.iter().filter_map(|item| {
            let reserved = item.reserved.as_ref()?;
            let free = reserved.reservations.iter().find(|r| r.is_free())?;
            Some(PickerRow {
                item,
                reservation: Some(free),
            })
        }));
        rows.sort_by(|a, b| {
            a.item
                .name
                .cmp(&b.item.name)
                .then_with(|| a.item.region_uid().cmp(&b.item.region_uid()))
        });
    }
    let on_demand = items.iter().filter(|item| item.available > 0);
    rows.extend(
        group_by_family(on_demand)
            .into_iter()
            .flat_map(|(_, group)| group)
            .map(|item| PickerRow {
                item,
                reservation: None,
            }),
    );
    rows
}

/// `8× NVIDIA B300`. The picker has no group headers, so the model sits in
/// the row.
fn picker_gpu(spec: &InventorySpec) -> String {
    match gpu_label(spec) {
        Some(label) if spec.gpu_count > 0 => {
            format!("{} {label}", format::gpu_count(spec.gpu_count))
        }
        Some(label) => label,
        None => "–".to_string(),
    }
}

/// The picker's rows as aligned table lines no wider than `max_width`.
/// dialoguer redraws a wrapped row wrongly, so a terminal too narrow for
/// the full table loses the labels, then the CPU vendor, and only then has
/// its rows cut short.
fn picker_table(rows: &[PickerRow<'_>], max_width: usize) -> PickerTable {
    let specs: Vec<RowSpecs> = rows.iter().map(|row| RowSpecs::of(row.item)).collect();
    let sku = (
        "SKU",
        rows.iter().map(|row| row.item.name.clone()).collect(),
    );
    let gpu = (
        "GPU",
        rows.iter().map(|row| picker_gpu(&row.item.spec)).collect(),
    );
    let cpu = ("CPU", specs.iter().map(|s| s.cpu.clone()).collect());
    let cores = ("CORES", specs.iter().map(|s| s.cores.clone()).collect());
    let memory = ("MEMORY", specs.iter().map(|s| s.memory.clone()).collect());
    let price = (
        "PRICE",
        rows.iter()
            .map(|row| format::cost_per_hour(row.item.cost_per_hour))
            .collect(),
    );
    let avail = ("AVAIL", rows.iter().map(PickerRow::stock).collect());
    let labels: PickerColumn = ("", rows.iter().map(|row| labels_cell(row.item)).collect());

    let compact = [&sku, &gpu, &cores, &memory, &price, &avail];
    let plain = [&sku, &gpu, &cpu, &cores, &memory, &price, &avail];
    let mut full = plain.to_vec();
    if labels.1.iter().any(|cell| !cell.is_empty()) {
        full.push(&labels);
    }

    // Two columns are taken by the marker dialoguer puts in front of a row.
    let room = max_width.saturating_sub(PICKER_INDENT);
    for columns in [&full[..], &plain[..]] {
        let table = align(columns);
        if table.fits(room) {
            return table;
        }
    }
    let mut table = align(&compact);
    table.header = clip(&table.header, room);
    for line in &mut table.lines {
        *line = clip(line, room);
    }
    table
}

type PickerColumn = (&'static str, Vec<String>);

fn align(columns: &[&PickerColumn]) -> PickerTable {
    let widths: Vec<usize> = columns
        .iter()
        .map(|(title, cells)| {
            cells
                .iter()
                .map(|cell| cell.chars().count())
                .max()
                .unwrap_or(0)
                .max(title.chars().count())
        })
        .collect();
    let line = |cell: &dyn Fn(&PickerColumn) -> &str| {
        columns
            .iter()
            .zip(&widths)
            .map(|(column, width)| format!("{:<width$}", cell(column)))
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_string()
    };
    let count = columns.first().map_or(0, |(_, cells)| cells.len());
    PickerTable {
        header: line(&|(title, _)| title),
        lines: (0..count)
            .map(|row| line(&|(_, cells)| &cells[row]))
            .collect(),
    }
}

impl PickerTable {
    /// dialoguer measures a row in bytes, so the bytes have to fit, not just
    /// the characters.
    fn fits(&self, room: usize) -> bool {
        std::iter::once(&self.header)
            .chain(&self.lines)
            .all(|line| line.len() <= room)
    }
}

/// Cuts `line` to at most `room` bytes, ending it with `…` when shortened.
fn clip(line: &str, room: usize) -> String {
    if line.len() <= room {
        return line.to_string();
    }
    let budget = room.saturating_sub(ELLIPSIS.len());
    let mut clipped = String::new();
    for c in line.chars() {
        if clipped.len() + c.len_utf8() > budget {
            break;
        }
        clipped.push(c);
    }
    clipped.truncate(clipped.trim_end().len());
    clipped.push_str(ELLIPSIS);
    clipped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::Auth;
    use crate::client::Client;
    use crate::output::OutputFormat;

    /// Inventory rows as the org-scoped route returns them.
    fn inventory(json: serde_json::Value) -> Vec<Inventory> {
        serde_json::from_value(json).expect("inventory fixture")
    }

    fn fixture() -> Vec<Inventory> {
        inventory(serde_json::json!([
            {
                "name": "cpu-small", "display_name": "CPU", "type": "vm", "gpu": false,
                "spec": {"cpu_millicores": 4000, "cpu_vendor": "AMD", "cpu_model": "EPYC-v4",
                         "memory_mib": 8192},
                "cost_per_hour": 0.2, "available": 5, "labels": []
            },
            {
                "name": "h100-small", "display_name": "H100", "type": "vm", "gpu": true,
                "spec": {"gpu_vendor": "NVIDIA", "gpu_model": "H100", "gpu_count": 1,
                         "gpu_type": "NVIDIA-H100", "cpu_millicores": 12000, "vcpu": 12000,
                         "cpu_vendor": "INTEL"},
                "cost_per_hour": 3.5, "available": 0, "labels": ["Spot Instance"]
            },
            {
                "name": "b300-xlarge", "display_name": "B300", "type": "vm", "gpu": true,
                "spec": {"gpu_vendor": "NVIDIA", "gpu_model": "B300", "gpu_count": 8,
                         "gpu_type": "NVIDIA-B300-1536G", "cpu_millicores": 160000,
                         "cpu_vendor": "INTEL"},
                "cost_per_hour": 72.0, "available": 0, "labels": [],
                "reserved": {"count": 2, "reservations": [
                    {"uid": "rsv-free", "status": "ACTIVE", "workload_uid": null,
                     "reservation_end_at": "2027-03-01T00:00:00Z"},
                    {"uid": "rsv-used", "status": "ACTIVE", "workload_uid": "wrk-1",
                     "reservation_end_at": "2027-03-01T00:00:00Z"},
                    {"uid": "rsv-later", "status": "SCHEDULED", "workload_uid": null,
                     "reservation_end_at": "2027-06-01T00:00:00Z"}
                ]}
            },
            {
                // Alias-only spec: no gpu_vendor / gpu_model, and no CPU fields.
                "name": "bm-h100", "display_name": "BM H100", "type": "bm", "gpu": true,
                "spec": {"gpu_count": 8, "gpu_type": "NVIDIA-H100"},
                "region": {"uid": "aus", "display_name": "Austin"},
                "cost_per_hour": 28.0, "available": 0, "labels": [],
                "reserved": {"count": 0, "reservations": [
                    {"uid": "rsv-down", "status": "DEGRADED", "workload_uid": null,
                     "reservation_end_at": "2027-03-01T00:00:00Z"}
                ]}
            }
        ]))
    }

    fn names(items: &[Inventory]) -> Vec<&str> {
        items.iter().map(|i| i.name.as_str()).collect()
    }

    #[test]
    fn reservations_are_counted_by_what_can_still_be_claimed() {
        let items = fixture();
        // Held: every status. Free: ACTIVE with no workload on it.
        assert_eq!(
            (items[2].reserved_total(), items[2].reserved_free()),
            (3, 1)
        );
        assert_eq!(
            (items[3].reserved_total(), items[3].reserved_free()),
            (1, 0)
        );
        assert_eq!(
            (items[0].reserved_total(), items[0].reserved_free()),
            (0, 0)
        );

        assert_eq!(reserved_cell(&items[2]), "3 (1 free)");
        assert_eq!(reserved_cell(&items[3]), "1 (0 free)");
        assert_eq!(reserved_cell(&items[0]), "–");
    }

    #[test]
    fn available_keeps_skus_with_a_free_reservation() {
        let mut items = fixture();
        apply_filters(&mut items, true, false);
        // h100-small has nothing; bm-h100 only holds a degraded reservation.
        assert_eq!(names(&items), ["cpu-small", "b300-xlarge"]);
    }

    #[test]
    fn reserved_keeps_only_skus_the_org_holds_reservations_on() {
        let mut items = fixture();
        apply_filters(&mut items, false, true);
        assert_eq!(names(&items), ["b300-xlarge", "bm-h100"]);

        apply_filters(&mut items, true, true);
        assert_eq!(names(&items), ["b300-xlarge"]);
    }

    #[test]
    fn plain_rows_keep_old_positions_and_append_the_new_columns() {
        let items = fixture();
        let columns = PLAIN_HEADER.split('\t').count();
        for item in &items {
            assert_eq!(plain_row(item).split('\t').count(), columns);
        }
        // CORES sits where VCPU was, and AVAIL is still the 8th column.
        let row = plain_row(&items[2]);
        let cells: Vec<&str> = row.split('\t').collect();
        assert_eq!(cells[0], "b300-xlarge");
        assert_eq!(cells[4], "160");
        assert_eq!(cells[7], "0");
        assert_eq!(cells[8], "B300");
        assert_eq!(&cells[9..], ["3", "1", "", "Intel", "NVIDIA"]);

        assert!(plain_row(&items[1]).ends_with("\t0\t0\tSpot Instance\tIntel\tNVIDIA"));
        // No vendor fields at all: a dash for the CPU, nothing for the GPU.
        assert!(plain_row(&items[3]).ends_with("\t1\t0\t\t–\t"));
    }

    #[test]
    fn sku_column_grows_to_the_longest_name() {
        let mut items = fixture();
        // Every fixture name is shorter than the minimum.
        let narrow = Layout::of(&items);
        assert_eq!(narrow.sku, COL_SKU);

        items[0].name = "b300-xlarge-intel-1536g-ncc".to_string();
        let wide = Layout::of(&items);
        assert_eq!(wide.sku, 27);
        assert_eq!(wide.width(), narrow.width() + 10);
    }

    #[test]
    fn cpu_column_grows_to_the_longest_vendor() {
        let mut items = fixture();
        assert_eq!(Layout::of(&items).cpu, COL_CPU);

        items[0].spec.cpu_vendor = Some("Qualcomm".to_string());
        assert_eq!(Layout::of(&items).cpu, "Qualcomm".len());
    }

    #[test]
    fn reserved_section_summarises_what_is_free_and_when_it_ends() {
        let items = fixture();
        // Three held, one claimable; the earliest of the two end dates.
        assert_eq!(reserved_summary(&items[2]), "1 of 3 free · ends 2027-03-01");
        assert_eq!(reserved_summary(&items[3]), "0 of 1 free · ends 2027-03-01");
    }

    #[test]
    fn reserved_lists_one_row_per_reservation() {
        let items = fixture();
        let uids = |free_only| -> Vec<String> {
            reservation_rows(&items, free_only)
                .into_iter()
                .map(|(item, r)| format!("{}:{}", item.name, r.uid))
                .collect()
        };
        assert_eq!(
            uids(false),
            [
                "b300-xlarge:rsv-free",
                "b300-xlarge:rsv-used",
                "b300-xlarge:rsv-later",
                "bm-h100:rsv-down"
            ]
        );
        // `--available` keeps only what a workload can still be placed on.
        assert_eq!(uids(true), ["b300-xlarge:rsv-free"]);
    }

    /// The fixture with stock on the spot SKU and on the reserved one, so a
    /// SKU that is both reserved and on sale is covered.
    fn deployable() -> Vec<Inventory> {
        let mut items = fixture();
        items[1].available = 18;
        items[2].available = 2;
        items
    }

    fn picked(rows: &[PickerRow<'_>]) -> Vec<String> {
        rows.iter().map(PickerRow::answer).collect()
    }

    #[test]
    fn picker_pins_free_reservations_above_on_demand_stock() {
        let items = deployable();
        // bm-h100 is held but DEGRADED, and sold out: nothing to deploy on.
        assert_eq!(
            picked(&picker_rows(&items, true)),
            [
                "b300-xlarge · reservation rsv-free",
                "cpu-small",
                "h100-small",
                "b300-xlarge"
            ]
        );
        // An explicit `--reservation` leaves only the on-demand rows.
        assert_eq!(
            picked(&picker_rows(&items, false)),
            ["cpu-small", "h100-small", "b300-xlarge"]
        );
    }

    #[test]
    fn picker_rows_read_like_the_inventory_table() {
        let items = deployable();
        let table = picker_table(&picker_rows(&items, true), 120);
        assert_eq!(
            table.header,
            "SKU          GPU             CPU    CORES  MEMORY  PRICE      AVAIL"
        );
        assert_eq!(
            table.lines,
            [
                "b300-xlarge  8× NVIDIA B300  Intel  160    –       $72.00/hr  reserved · 1 free",
                "cpu-small    –               AMD    4      8 GiB   $0.20/hr   5",
                "h100-small   1× NVIDIA H100  Intel  12     –       $3.50/hr   18                 Spot Instance",
                "b300-xlarge  8× NVIDIA B300  Intel  160    –       $72.00/hr  2",
            ]
        );
    }

    #[test]
    fn picker_sheds_columns_rather_than_wrap() {
        let items = deployable();
        let rows = picker_rows(&items, true);
        let widest = |table: &PickerTable| {
            std::iter::once(&table.header)
                .chain(&table.lines)
                .map(|line| line.len() + PICKER_INDENT)
                .max()
                .unwrap_or(0)
        };

        let full = picker_table(&rows, 120);
        assert!(full.lines[2].ends_with("Spot Instance"));

        // One column short of the full table: the labels go first.
        let plain = picker_table(&rows, widest(&full) - 1);
        assert!(plain.header.contains("CPU"));
        assert!(!plain.lines[2].contains("Spot Instance"));

        // Then the CPU vendor, and past that the rows are cut to fit.
        let narrow = picker_table(&rows, 40);
        assert!(!narrow.header.contains("CPU"));
        assert!(narrow.lines[0].ends_with(ELLIPSIS));
        assert!(widest(&narrow) <= 40);
    }

    #[test]
    fn a_named_reservation_settles_the_sku() {
        let items = fixture();
        let holder = |uid| items.iter().find(|item| holds(item, uid)).map(|i| &i.name);
        assert_eq!(holder("rsv-used").map(String::as_str), Some("b300-xlarge"));
        assert_eq!(holder("rsv-down").map(String::as_str), Some("bm-h100"));
        assert_eq!(holder("rsv-unknown"), None);
    }

    #[test]
    fn piped_reservations_carry_every_field_the_api_sends() {
        let items = fixture();
        let rows = reservation_rows(&items, false);
        let columns = RESERVATIONS_PLAIN_HEADER.split('\t').count();
        for (item, reservation) in &rows {
            assert_eq!(
                reservation_plain_row(item, reservation).split('\t').count(),
                columns
            );
        }
        assert_eq!(
            reservation_plain_row(rows[1].0, rows[1].1),
            "rsv-used\tb300-xlarge\tVM\t–\tACTIVE\twrk-1\t2027-03-01"
        );
        assert_eq!(
            reservation_plain_row(rows[3].0, rows[3].1),
            "rsv-down\tbm-h100\tBM\taus\tDEGRADED\t–\t2027-03-01"
        );
    }

    #[test]
    fn labels_survive_parsing_and_sit_under_their_sku() {
        let items = fixture();
        assert_eq!(items[1].labels, ["Spot Instance"]);
        assert_eq!(labels_line(&labels_cell(&items[1])), "↳ Spot Instance");
        assert_eq!(labels_cell(&items[0]), "");

        let json = serde_json::to_value(&items[1]).expect("json");
        assert_eq!(json["labels"], serde_json::json!(["Spot Instance"]));
    }

    #[test]
    fn cpu_is_split_into_vendor_and_cores() {
        let items = fixture();
        // API sends millicores in both cpu_millicores and the vcpu alias.
        let amd = RowSpecs::of(&items[0]);
        assert_eq!((amd.cpu.as_str(), amd.cores.as_str()), ("AMD", "4"));
        let intel = RowSpecs::of(&items[1]);
        assert_eq!((intel.cpu.as_str(), intel.cores.as_str()), ("Intel", "12"));
        let unknown = RowSpecs::of(&items[3]);
        assert_eq!((unknown.cpu.as_str(), unknown.cores.as_str()), ("–", "–"));

        assert_eq!(cpu_label(&items[0].spec).as_deref(), Some("AMD EPYC-v4"));
        assert_eq!(cpu_label(&items[1].spec).as_deref(), Some("Intel"));
        assert_eq!(cpu_label(&items[3].spec), None);

        assert_eq!(format::cores(500), "0.5");
        assert_eq!(format::cores(2250), "2.25");
    }

    #[test]
    fn vendors_are_tidied_and_unknown_ones_left_as_sent() {
        assert_eq!(format::vendor("INTEL"), "Intel");
        assert_eq!(format::vendor("intel"), "Intel");
        assert_eq!(format::vendor("NVIDIA"), "NVIDIA");
        assert_eq!(format::vendor("AMD"), "AMD");
        assert_eq!(format::vendor("Ampere"), "Ampere");
    }

    #[test]
    fn gpu_comes_from_the_model_with_the_alias_as_fallback() {
        let items = fixture();
        // Model wins: the pool name in gpu_type no longer splits the family.
        assert_eq!(hardware_family(&items[2]), "B300");
        assert_eq!(family_title(&items[2]), "NVIDIA B300");
        assert_eq!(gpu_label(&items[2].spec).as_deref(), Some("NVIDIA B300"));
        assert_eq!(family_title(&items[1]), "NVIDIA H100");

        // Alias only: it already names the vendor, so none is added.
        assert_eq!(family_title(&items[3]), "H100");
        assert_eq!(gpu_label(&items[3].spec).as_deref(), Some("NVIDIA-H100"));

        // No GPU at all.
        assert_eq!(family_title(&items[0]), "CPU");
        assert_eq!(gpu_label(&items[0].spec), None);
    }

    #[test]
    fn groups_keep_their_rank_with_the_vendor_in_the_title() {
        let items = fixture();
        let titles: Vec<String> = group_by_family(&items)
            .into_iter()
            .map(|(title, _)| title)
            .collect();
        // Alias-only `H100` and `NVIDIA H100` share a rank and sort by title.
        assert_eq!(titles, ["CPU", "H100", "NVIDIA H100", "NVIDIA B300"]);
    }

    #[test]
    fn reservation_line_shows_assignment_and_end_date() {
        colored::control::set_override(false);
        let items = fixture();
        let reservations = &items[2].reserved.as_ref().expect("reserved").reservations;
        assert_eq!(
            reservation_line(&reservations[0]),
            "rsv-free · ● active · unassigned · ends 2027-03-01"
        );
        assert_eq!(
            reservation_line(&reservations[1]),
            "rsv-used · ● active · wrk-1 · ends 2027-03-01"
        );
        colored::control::unset_override();
    }

    #[test]
    fn deploy_hint_names_the_family_and_bm_region() {
        let items = fixture();
        assert_eq!(
            deploy_hint(&items[2], "rsv-free"),
            "deploy on a free reservation: targon vm deploy --resource b300-xlarge --reservation rsv-free"
        );
        assert_eq!(
            deploy_hint(&items[3], "rsv-down"),
            "deploy on a free reservation: targon bm deploy --resource bm-h100 --region aus --reservation rsv-down"
        );
    }

    #[tokio::test]
    async fn reserved_requires_an_organization() {
        let client = Client::builder()
            .auth(Some(Auth::Bearer("test".to_string())))
            .build()
            .expect("test client");
        let ctx = Context::new(
            client,
            OutputFormat::Human,
            "default".to_string(),
            "https://example.test".to_string(),
            None,
            None,
        );

        // Fails on the missing org before any request is made.
        let error = list(&ctx, None, false, None, false, true)
            .await
            .expect_err("org should be required")
            .to_string();
        assert!(error.contains("targon org use <slug>"));
    }
}
