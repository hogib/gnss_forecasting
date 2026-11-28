# Where the files of this folder come from

- `held_out_stations.txt`: copy of `catalog/held_out_stations.txt` of
  https://github.com/hogib/forecasting_earthquakes_hopefully at commit 09d413ba79f23ba6cb404ae261d81a4fb30555b5, copied on 2026-11-28 and not
  changed. The Marmara / Silivri stations: nothing in this repo reads their recordings until a freeze is
  declared. sha256 41c15475cb46b34302d9e83e911b141f88ae6839267cf23be5a25d0231293750
- `events_m5_usgs.csv`: copy of `catalog/events.csv` of
  https://github.com/hogib/forecasting_earthquakes_hopefully at commit 09d413ba79f23ba6cb404ae261d81a4fb30555b5,
  copied on 2026-11-28 and not changed. That file is itself a copy of `src/tdvms/data/events.csv` of
  https://github.com/hogib/tdvms-pull at commit 742c9a4f2fd0fcff699e7eb38ac3c5bfb5cd0a45: the earthquakes of
  magnitude 5 and above in and around Turkey from 1990 on (USGS ids), time in UTC. These are the events of the
  question. sha256 90cfac12cb528ee38007f8e012f2420895b3ea95786c46d10ac7c87be3346dfd
