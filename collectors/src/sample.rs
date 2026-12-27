//! The live reading the dashboard asks for every refresh.

use crate::gpu::graphics_devices;
use crate::npu::npus;
use crate::network::{adapter_details, network_apps, sockets_now, wifi_links};
use crate::power::{battery_supplies, battery_sysfs, power_parts};
use crate::sensors::{display_temperatures, hardware, slowdowns};
use crate::util::*;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;

#[derive(Default, Clone, Copy)]
pub struct Options {
    pub details: bool,
    pub quick: bool,
    pub graphics: bool,
    pub process_graphics: bool,
    pub apps: bool,
    pub wifi: bool,
    pub power: bool,
    /// List the processes that have an NPU open (the GPU page).
    pub npu_apps: bool,
}

/// Bytes read from and written to drives. Only your own processes are readable.
fn process_io(entry: &str) -> Value {
    let values: Vec<i64> = regex!(r"(?m)^(?:read_bytes|write_bytes): (\d+)")
        .captures_iter(&read(format!("{entry}/io")))
        .filter_map(|found| found[1].parse().ok())
        .collect();
    if values.len() == 2 { json!(values) } else { Value::Null }
}

/// GPU time in ns on the busiest engine, where the driver reports it in fdinfo.
fn process_gpu(entry: &str, seen: &mut HashSet<(Option<String>, Option<String>)>) -> Value {
    let mut engines: Map<String, Value> = Map::new();
    let Ok(descriptors) = fs::read_dir(format!("{entry}/fd")) else { return Value::Null };
    for descriptor in descriptors {
        let Ok(descriptor) = descriptor else { return Value::Null };
        let Ok(target) = fs::read_link(descriptor.path()) else { return Value::Null };
        if !target.as_os_str().as_bytes().starts_with(b"/dev/dri/") {
            continue;
        }
        let info = read(format!("{entry}/fdinfo/{}", descriptor.file_name().to_string_lossy()));
        let client = regex!(r"(?m)^drm-client-id:\s*(\d+)").captures(&info).map(|found| found[1].to_owned());
        let device = regex!(r"(?m)^drm-pdev:\s*(\S+)").captures(&info).map(|found| found[1].to_owned());
        // Duplicated descriptors report the same client again.
        if client.is_none() || !seen.insert((device, client)) {
            continue;
        }
        for found in regex!(r"(?m)^drm-engine-(\S+):\s*(\d+) ns").captures_iter(&info) {
            if found[1].starts_with("capacity-") {
                continue;
            }
            let value: i64 = found[2].parse().unwrap_or(0);
            let total = engines.get(&found[1]).and_then(Value::as_i64).unwrap_or(0) + value;
            engines.insert(found[1].to_owned(), json!(total));
        }
    }
    engines.values().filter_map(Value::as_i64).max().map_or(Value::Null, |busiest| json!(busiest))
}

pub fn processes(gpu: bool, network: bool) -> Vec<Value> {
    let mut rows = Vec::new();
    let mut clients = HashSet::new();
    // Only TCP keeps a byte count per connection, and only your own apps are visible.
    let sockets = (gpu && network && which("ss").is_some()).then(sockets_now);
    let me = unsafe { libc::getuid() };
    let page = sysconf(libc::_SC_PAGESIZE);
    let own = std::process::id().to_string();
    let Ok(entries) = fs::read_dir("/proc") else { return rows };
    for entry in entries.flatten() {
        let pid = entry.file_name().to_string_lossy().into_owned();
        if !is_digits(&pid) || pid == own {
            continue;
        }
        let path = format!("/proc/{pid}");
        let stat = read(format!("{path}/stat"));
        let (Some(opening), Some(closing)) = (stat.find('('), stat.rfind(')')) else { continue };
        let parts: Vec<&str> = stat.get(closing + 2..).unwrap_or("").split_whitespace().collect();
        if parts.len() < 22 {
            continue;
        }
        let Ok(info) = fs::metadata(&path) else { continue };
        let mut uid = info.uid();
        let field = |index: usize| parts[index].parse::<i64>().unwrap_or(0);
        // Protected processes look root-owned from outside; kernel threads (PF_KTHREAD) really are.
        if uid == 0 && field(6) & 0x20_0000 == 0 {
            if let Some(found) = regex!(r"(?m)^Uid:\s+\d+\s+(\d+)").captures(&read(format!("{path}/status"))) {
                uid = found[1].parse().unwrap_or(uid);
            }
        }
        let mine = me == 0 || me == uid;
        let pid_number: i64 = pid.parse().unwrap_or(0);
        rows.push(json!({
            "pid": pid_number, "name": &stat[opening + 1..closing.max(opening + 1)], "status": parts[0], "threads": field(17),
            "ticks": field(11) + field(12), "start": parts[19], "rss": field(21).max(0) * page, "user": username(uid),
            "io": if mine { process_io(&path) } else { Value::Null },
            "gpuTime": if gpu && mine { process_gpu(&path, &mut clients) } else { Value::Null },
            "sockets": match &sockets {
                Some(sockets) if mine => json!(sockets.get(&pid_number).cloned().unwrap_or_default()),
                _ => Value::Null,
            },
        }));
    }
    rows
}

pub fn storage() -> Vec<Value> {
    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    let table = fs::read("/proc/self/mountinfo").unwrap_or_default();
    for line in table.split(|byte| *byte == b'\n') {
        let line = String::from_utf8_lossy(line);
        let Some((left, right)) = line.split_once(" - ") else { continue };
        let fields: Vec<&str> = left.split_whitespace().collect();
        let mut rest = right.split_whitespace();
        let (Some(kind), Some(device)) = (rest.next(), rest.next()) else { continue };
        if fields.len() < 5 || ["nfs", "nfs4", "cifs", "smb3", "autofs", "fuse.sshfs"].contains(&kind) {
            continue;
        }
        if !device.starts_with("/dev/") && kind != "overlay" && kind != "zfs" {
            continue;
        }
        // Bind mounts share filesystem capacity. Keep distinct subvolumes only when they have a different device.
        let identity = (fields[2].to_owned(), device.to_owned());
        if seen.contains(&identity) {
            continue;
        }
        let mount = String::from_utf8_lossy(&unescape_octal(fields[4].as_bytes())).into_owned();
        let Ok(path) = std::ffi::CString::new(mount.clone()) else { continue };
        let mut info: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(path.as_ptr(), &mut info) } != 0 {
            continue;
        }
        if info.f_blocks > 0 {
            seen.insert(identity);
            let unit = info.f_frsize as u64;
            rows.push(json!({
                "name": mount, "device": device, "kind": kind, "total": info.f_blocks as u64 * unit,
                "used": (info.f_blocks - info.f_bfree) as u64 * unit, "available": info.f_bavail as u64 * unit,
                "readOnly": info.f_flag & libc::ST_RDONLY != 0,
            }));
        }
    }
    rows.sort_by(|a, b| get_str(a, "name").cmp(get_str(b, "name")));
    rows
}

/// The filesystems about to run out of room, fullest first: 95% full or more, with under 50 GB left, so a huge drive with
/// plenty to spare stays quiet. Leaves out what is full on purpose or can't be written: read-only images, boot partitions
/// and other small ones, and removable drives.
pub fn low_disks(mounts: &[Value]) -> Vec<Value> {
    let number = |row: &Value, key: &str| row[key].as_f64().unwrap_or(0.0);
    let mut rows: Vec<Value> = mounts
        .iter()
        .filter_map(|row| {
            let name = get_str(row, "name");
            let (used, available) = (number(row, "used"), number(row, "available"));
            let percent = 100.0 * used / (used + available).max(1.0);
            let removable = ["/run/media/", "/media/"].iter().any(|folder| name.starts_with(folder));
            let ignored = truthy(row.get("readOnly")) || removable || number(row, "total") < 4e9;
            (!ignored && percent >= 95.0 && available < 50e9)
                .then(|| json!({"name": name, "percent": percent, "available": row["available"], "total": row["total"]}))
        })
        .collect();
    rows.sort_by(|a, b| number(b, "percent").total_cmp(&number(a, "percent")));
    rows
}

fn meminfo() -> Map<String, Value> {
    let mut memory = Map::new();
    for line in read("/proc/meminfo").lines() {
        if let Some((key, value)) = line.split_once(':') {
            let kib: i64 = value.split_whitespace().next().and_then(|text| text.parse().ok()).unwrap_or(0);
            memory.insert(key.into(), json!(kib * 1024));
        }
    }
    memory
}

pub fn sample(options: Options) -> Map<String, Value> {
    let root = sys();
    let mut cpu = Map::new();
    for line in read("/proc/stat").lines() {
        let mut cells = line.split_whitespace();
        let Some(key) = cells.next().filter(|key| key.starts_with("cpu")) else { continue };
        let counters: Vec<i64> = cells.take(8).map(|cell| cell.parse().unwrap_or(0)).collect();
        let idle = counters.get(3).unwrap_or(&0) + counters.get(4).unwrap_or(&0);
        cpu.insert(key.into(), json!([counters.iter().sum::<i64>(), idle]));
    }
    let mut core_names: Vec<&String> = cpu.keys().filter(|key| *key != "cpu").collect();
    core_names.sort_by_key(|key| key[3..].parse::<i64>().unwrap_or(0));
    let mut cores = Map::new();
    for core in core_names {
        let freq = read(root.join(format!("devices/system/cpu/{core}/cpufreq/scaling_cur_freq")));
        cores.insert(core.clone(), if is_digits(&freq) { json!(freq.parse::<f64>().unwrap_or(0.0) / 1000.0) } else { Value::Null });
    }
    let mut net = Map::new();
    for line in read("/proc/net/dev").lines().skip(2) {
        let Some((interface, counters)) = line.rsplit_once(':') else { continue };
        let values: Vec<i64> = counters.split_whitespace().map(|cell| cell.parse().unwrap_or(0)).collect();
        if interface.trim() != "lo" && values.len() > 8 {
            net.insert(interface.trim().into(), json!([values[0], values[8]]));
        }
    }
    let mut disks = Map::new();
    let mut physical = Vec::new();
    for line in read("/proc/diskstats").lines() {
        let values: Vec<&str> = line.split_whitespace().collect();
        if values.len() < 14 {
            continue;
        }
        let disk = values[2];
        let block = root.join("class/block").join(disk);
        if disk.starts_with("loop") || disk.starts_with("ram") || block.join("partition").exists() {
            continue;
        }
        let value = |index: usize| values[index].parse::<i64>().unwrap_or(0);
        // Bytes read and written, busy ms, then reads, read ms, writes, write ms, requests waiting.
        disks.insert(disk.into(), json!([value(5) * 512, value(9) * 512, value(12), value(3), value(6), value(7), value(10), value(11)]));
        if block.join("device").exists() {
            physical.push(disk.to_owned());
        }
    }
    let (mut disk_info, mut network_info) = (Map::new(), Map::new());
    if options.details {
        for disk in disks.keys() {
            let device = root.join("class/block").join(disk);
            let model = read(device.join("device/model"));
            disk_info.insert(disk.clone(), json!({
                "model": if model.is_empty() { read(device.join("dm/name")) } else { model },
                "capacity": numeric(device.join("size"), 1.0).map(|sectors| sectors * 512.0),
            }));
        }
        network_info = adapter_details(net.keys());
    }
    let load_text = read("/proc/loadavg");
    let load: Vec<&str> = load_text.split_whitespace().collect();
    let mut pressure = Map::new();
    for resource in ["cpu", "memory", "io"] {
        let text = read(format!("/proc/pressure/{resource}"));
        let found = regex!(r"(?m)^some avg10=([\d.]+)").captures(&text);
        pressure.insert(resource.into(), json!(found.and_then(|found| found[1].parse::<f64>().ok())));
    }
    let (raw_temperatures, power) = hardware();
    let (temperatures, alerts) = display_temperatures(&raw_temperatures);
    let gpus = graphics_devices(&raw_temperatures, options.graphics);
    let cpuinfo = read("/proc/cpuinfo");
    let model = regex!(r"(?m)^(?:model name|Hardware)\s*:\s*(.+)$")
        .captures(&cpuinfo)
        .map(|found| found[1].to_owned())
        .unwrap_or_else(|| read(root.join("devices/virtual/dmi/id/product_name")));
    // The battery's live draw and charge from sysfs, every sample, so the dashboard can chart it.
    let now = battery_sysfs();
    let battery_now: Map<String, Value> = if now.is_empty() {
        Map::new()
    } else {
        ["percentage", "watts", "state", "onBattery", "seconds", "energy"]
            .iter()
            .map(|key| (key.to_string(), now.get(*key).cloned().unwrap_or(Value::Null)))
            .collect()
    };
    let tasks = fs::read_dir("/proc").map_or(0, |entries| entries.flatten().filter(|entry| is_digits(&entry.file_name().to_string_lossy())).count());
    let threads = load.get(3).and_then(|text| text.split('/').nth(1)).and_then(|text| text.parse::<i64>().ok()).unwrap_or(0);
    let system = uname();
    let slowdown = slowdowns(&gpus);
    let mounts = storage();
    let result = json!({
        "profile": read(root.join("firmware/acpi/platform_profile")), "laptopBattery": !battery_supplies().is_empty(),
        "batteryNow": battery_now, "time": monotonic(), "ticksPerSecond": sysconf(libc::_SC_CLK_TCK),
        "cpu": cpu, "cores": cores, "mem": meminfo(), "net": net, "disks": disks,
        "physicalDisks": physical, "diskInfo": disk_info, "networkInfo": network_info,
        "load": load.iter().take(3).collect::<Vec<_>>(), "tasks": [tasks, threads],
        "uptime": read("/proc/uptime").split_whitespace().next().and_then(|text| text.parse::<f64>().ok()).unwrap_or(0.0),
        "kernel": system.release, "arch": system.machine, "model": model,
        "pressure": pressure, "processes": if options.power {
            // The power page ranks apps by CPU and GPU, without network connections.
            processes(true, false)
        } else if options.quick {
            Vec::new()
        } else {
            processes(options.process_graphics, true)
        },
        "lowDisks": low_disks(&mounts), "mounts": if options.details { mounts } else { Vec::new() }, "temperatures": temperatures, "temperatureAlerts": alerts,
        "gpus": gpus, "npus": npus(&raw_temperatures, options.npu_apps), "power": power, "slowdown": slowdown,
        "powerParts": if options.power { power_parts() } else { Value::Null },
        "networkApps": if options.apps { network_apps() } else { Value::Null },
        "wifi": if options.wifi { json!(wifi_links()) } else { Value::Null },
    });
    match result {
        Value::Object(map) => map,
        _ => unreachable!(),
    }
}

pub fn meminfo_bytes() -> Map<String, Value> {
    meminfo()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disk(name: &str, total: f64, available: f64, read_only: bool) -> Value {
        json!({"name": name, "total": total, "used": total - available, "available": available, "readOnly": read_only})
    }

    #[test]
    fn warns_only_about_disks_running_out_of_room() {
        let mounts = [
            disk("/", 200e9, 6.5e9, false),                // 97% full
            disk("/srv", 100e9, 1e9, false),               // 99%: listed first
            disk("/data", 910e9, 111e9, false),            // 88%
            disk("/archive", 8e12, 200e9, false),          // 97.5%, but 200 GB left
            disk("/snap/core", 5e9, 0.0, true),            // an image, always full
            disk("/boot", 1e9, 0.01e9, false),             // small
            disk("/run/media/me/USB", 64e9, 0.1e9, false), // filled on purpose
        ];
        let low = low_disks(&mounts);
        assert_eq!(low.iter().map(|row| get_str(row, "name")).collect::<Vec<_>>(), ["/srv", "/"]);
        assert!((low[1]["percent"].as_f64().unwrap() - 96.75).abs() < 0.01);
        assert!(low_disks(&[]).is_empty());
    }
}
