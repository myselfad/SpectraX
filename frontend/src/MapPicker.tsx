import L from "leaflet";
import { useEffect, useRef } from "react";

interface Props { lat: number; lon: number; sizeKm: number; onPick: (lat: number, lon: number) => void }

/** Street map with the outline of the area that will be fetched. */
export default function MapPicker({ lat, lon, sizeKm, onPick }: Props) {
  const el = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const box = useRef<L.Rectangle | null>(null);
  const pick = useRef(onPick);
  pick.current = onPick;

  useEffect(() => {
    const m = L.map(el.current!, { center: [lat, lon], zoom: 12 });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18, attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(m);
    m.on("click", (e) => { const p = e.latlng.wrap(); pick.current(+p.lat.toFixed(5), +p.lng.toFixed(5)); });
    box.current = L.rectangle([[lat, lon], [lat, lon]], { color: "#c8602a", weight: 2.5, fillOpacity: 0.12, interactive: false }).addTo(m);
    map.current = m;
    const o = new ResizeObserver(() => m.invalidateSize());
    o.observe(el.current!);
    return () => { o.disconnect(); m.remove(); map.current = null; };
  }, []);

  useEffect(() => {
    if (!map.current || !Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat) > 84) return;
    const dy = sizeKm / 2 / 111.32, dx = dy / Math.cos((lat * Math.PI) / 180);
    const b = L.latLngBounds([lat - dy, lon - dx], [lat + dy, lon + dx]);
    box.current!.setBounds(b);
    if (!map.current.getBounds().contains(b)) map.current.setView([lat, lon], 12);
  }, [lat, lon, sizeKm]);

  return <div ref={el} className="h-full min-h-80 w-full rounded-md" aria-label="Map. Click to choose a location, or type coordinates in the form." />;
}
